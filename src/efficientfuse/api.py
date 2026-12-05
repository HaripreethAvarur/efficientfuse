"""Calibrate and load fixed-shape inference executors for caller-supplied modules."""

from dataclasses import dataclass, replace
import hashlib
import keyword
from pathlib import Path
from threading import get_ident

from efficientfuse.config import ExperimentConfig
from efficientfuse.execution.buffers import InputContract, UnsupportedExecutionError
from efficientfuse.graph.capture import bind, capture_graph
from efficientfuse.graph.validate import UnsupportedGraphError
from efficientfuse.measurement.energy import NvmlEnergyMeter
from efficientfuse.measurement.environment import environment_report
from efficientfuse.partition.enumerate import PartitionSpec, enumerate_partitions, groups_from_cuts
from efficientfuse.planner.cache import DecisionCache
from efficientfuse.planner.calibrate import ExperimentContext, calibrate_context
from efficientfuse.planner.candidates import combine_candidates
from efficientfuse.planner.dispatch import CachedDispatcher
from efficientfuse.planner.identity import build_identity
from efficientfuse.planner.unified import StockRoute, UnifiedContext, calibrate_unified
from efficientfuse.records import fingerprint
from efficientfuse.workloads.inputs import validate_inputs
from efficientfuse.workloads.registry import get_definition, get_workload_spec
from efficientfuse.workloads.specs import TensorSpec, WorkloadSpec


@dataclass(frozen=True)
class _ModuleConfig(ExperimentConfig):
    _require_catalog = False
    relax_triton: bool = False


class PreparationError(RuntimeError):
    """An explicit cache or calibration outcome, with saved evidence when available."""

    def __init__(self, status, reason, *, decision_key, evidence=None):
        super().__init__(f"{status}: {reason}")
        self.status = status
        self.reason = reason
        self.decision_key = decision_key
        self.evidence = evidence


@dataclass
class PreparedModel:
    """A process-local executor. Close it when its CUDA resources are no longer needed."""

    _acquired: object
    _dispatcher: CachedDispatcher
    _owner: int
    cache_status: str
    selected_groups: tuple[tuple[str, ...], ...]
    execution_mode: str
    candidates_prepared: int
    decision_key: str
    calibration: dict | None
    stock_mode: str | None = None

    @property
    def route(self):
        return "stock" if self.stock_mode else "planner"

    @property
    def selected_id(self):
        return self._acquired.selected_id

    def run(self, inputs):
        """Run with a flat dictionary of named tensors matching the prepared signature."""
        if self._dispatcher.registry.closed:
            raise RuntimeError("Prepared model is closed")
        if get_ident() != self._owner:
            raise RuntimeError("Run on the thread used for preparation")
        return self._acquired.run(inputs)

    def close(self):
        self._dispatcher.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _partitions(graph, budget, *, catalog):
    """Retain all affordable catalog groupings, otherwise sample single stage cuts."""
    gaps = len(graph.stages) - 1
    if catalog and gaps < budget.bit_length() and (1 << gaps) <= budget:
        return enumerate_partitions(graph, max_partitions=budget)
    count = min(gaps, budget - 1)
    # Midpoints of equally spaced bins of stage boundaries, from left to right.
    boundaries = [(2 * index + 1) * gaps // (2 * count) for index in range(count)]
    stages = tuple(s.op_ids for s in graph.stages)
    cuts = [(0,) * gaps] + [tuple(int(i == boundary) for i in range(gaps)) for boundary in boundaries]
    key = graph.fingerprint
    return tuple(PartitionSpec(key, cut, groups_from_cuts(stages, cut)) for cut in cuts)


def _state_fingerprint(captured):
    """Hash used weights, buffers and lifted constants, including their layouts."""
    import torch

    digest = hashlib.sha256()
    for constant in captured.description.constants:
        value = getattr(captured.module, constant.name)
        if value.layout != torch.strided or value.is_quantized:
            raise UnsupportedGraphError(f"Unsupported captured tensor layout for {constant.name}")
        metadata = (constant.name, list(value.shape), str(value.dtype), list(value.stride()),
                    value.storage_offset(), str(value.device))
        digest.update(fingerprint(metadata).encode())
        digest.update(value.detach().cpu().resolve_conj().resolve_neg().contiguous()
                      .reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _canonical_config(value):
    """Convert compiler configuration containers to deterministic, typed JSON data."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, dict):
        entries = [(_canonical_config(k), _canonical_config(v)) for k, v in value.items()]
        return {"dict": sorted(entries, key=lambda entry: fingerprint(entry[0]))}
    if isinstance(value, (set, frozenset)):
        return {type(value).__name__: sorted(map(_canonical_config, value), key=fingerprint)}
    if isinstance(value, (list, tuple)):
        return {type(value).__name__: list(map(_canonical_config, value))}
    raise UnsupportedExecutionError(
        f"Cannot safely fingerprint compiler option of type {type(value).__name__}"
    )


def _compiler_identity():
    import torch
    from torch._inductor import config

    return {
        name: fingerprint(_canonical_config(module.get_config_copy()))
        for name, module in (("inductor_config", config), ("dynamo_config", torch._dynamo.config))
    }


def _context(model, inputs, *, workload, search_budget, rounds, seed, rtol, atol,
             gemm_backend, exclusive_gpu, relax_triton, replay_input_refresh, case=None):
    import torch

    if not isinstance(model, torch.nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    # Catalog wrappers carry a training flag even when their actual workload is in eval mode.
    if any(m.training for m in model.modules()):
        raise ValueError("Call model.eval() before prepare()")
    if not isinstance(inputs, dict) or any(not isinstance(k, str) or not k.isidentifier()
                                           or keyword.iskeyword(k) for k in inputs):
        raise ValueError("Expected a flat dict with Python keyword argument names and tensor values")
    names = tuple(sorted(inputs))
    contract = InputContract.from_inputs(inputs, names)
    device = str(contract.device)
    if not exclusive_gpu:
        raise UnsupportedExecutionError("Declare an exclusive GPU reservation with exclusive_gpu=True")
    cache_environment = environment_report(device, exclusive_gpu=True)
    meter = NvmlEnergyMeter.open(contract.device, exclusive_gpu=True)
    try:
        reason = meter.qualification_reason(meter.snapshot()) if meter.available else meter.reason
        if not meter.available or reason:
            raise UnsupportedExecutionError(f"GPU energy qualification failed: {reason}")
    finally:
        meter.close()
    if type(search_budget) is not int or search_budget < 1:
        raise ValueError("search_budget must be a positive grouping count including whole")
    if case is not None and workload is None:
        raise ValueError("A catalog case requires a workload name")
    definition = get_definition(workload, case=case) if workload is not None else None
    name = workload or f"{type(model).__module__}.{type(model).__qualname__}"
    policy = gemm_backend if gemm_backend is not None else definition.gemm_backend if definition else "default"
    rtol = rtol if rtol is not None else definition.rtol if definition else 2e-2
    atol = atol if atol is not None else definition.atol if definition else 2e-3
    if relax_triton is None:
        relax_triton = bool(case and policy == definition.gemm_backend and definition.relax_triton)
    if replay_input_refresh is None:
        replay_input_refresh = definition.replay_input_refresh if case else "always"
    if relax_triton and policy != "fuse_epilogue":
        raise ValueError("relax_triton requires the fuse_epilogue policy")
    config = _ModuleConfig(
        workload=name, cases=(case or "inference",), device=device, rounds=rounds, seed=seed,
        rtol=rtol, atol=atol, max_partitions=search_budget, eager_baseline=False,
        gemm_backend=policy, replay_input_refresh=replay_input_refresh, relax_triton=relax_triton,
    )
    if case is None:
        spec = WorkloadSpec(name, tuple(TensorSpec(s.name, s.shape, s.dtype.removeprefix("torch."))
                                        for s in contract.tensors), seed, rtol, atol)
    else:
        catalog_spec = get_workload_spec(workload, case, seed=seed)
        spec = replace(catalog_spec, inputs=tuple(sorted(catalog_spec.inputs, key=lambda s: s.name)),
                       rtol=rtol, atol=atol)
    ordered_inputs = {name: inputs[name] for name in names}
    validate_inputs(spec, ordered_inputs)
    target = bind(model, strict_output=True)
    captured = capture_graph(target, ordered_inputs, stages=definition.stages if definition else None)
    graph = captured.description
    state = _state_fingerprint(captured)
    settings = _compiler_identity()
    partitions = _partitions(graph, search_budget, catalog=definition is not None)
    specialization = {"weights_sha256": state, "input_contract": contract.to_dict(),
                      "compiler_settings": settings, "partition_policy": "catalog-exhaustive-or-even-single-cuts-v1"}
    candidates = combine_candidates(partitions, config.modes, fingerprint({
        "graph": graph.fingerprint, "config": config.to_dict(), **specialization,
    }))
    identity = build_identity(config, spec, graph, candidates, cache_environment)
    identity["module_specialization"] = specialization
    return ExperimentContext(config, target, spec, captured, candidates, cache_environment, identity, ordered_inputs)


def prepare(model, example_inputs, *, cache_dir, exclusive_gpu=False, workload=None,
            search_budget=4, rounds=5, seed=0, rtol=None, atol=None, gemm_backend=None,
            calibrate_on_miss=True, progress=None, relax_triton=None, replay_input_refresh=None,
            selection="planner", case=None):
    """Prepare a fixed-shape inference module and cache a validated decision.

    Use a named tensor dict. Pass a catalog workload name to retain its stage definitions
    and defaults. Pass its case name to use case-specific compiler and replay settings.
    A decision cache hit reconstructs one live executor using the caller's current weights.
    Use selection="unified" to add the four native stock modes to the same latency bound.
    Unified selection uses `rounds` for screening and ten fresh rounds for validation.
    """
    if selection not in ("planner", "unified"):
        raise ValueError("selection must be planner or unified")
    if selection == "unified" and (type(rounds) is not int or rounds < 3):
        raise ValueError("Unified selection requires at least three screening rounds")
    context = _context(
        model, example_inputs, workload=workload, search_budget=search_budget, rounds=rounds,
        seed=seed, rtol=rtol, atol=atol, gemm_backend=gemm_backend, exclusive_gpu=exclusive_gpu,
        relax_triton=relax_triton, replay_input_refresh=replay_input_refresh, case=case,
    )
    if selection == "unified":
        context = UnifiedContext(context)
    root = Path(cache_dir).resolve()
    dispatcher = CachedDispatcher(root, root / "dispatch")
    calibration = None
    try:
        lookup = DecisionCache(root).lookup(context.identity)
        if lookup.status != "hit":
            if not calibrate_on_miss or lookup.status != "miss":
                raise PreparationError(lookup.status, lookup.reason, decision_key=lookup.key)
            calibrate = calibrate_unified if selection == "unified" else calibrate_context
            calibration = calibrate(
                context, output_dir=root / "calibration", cache_dir=root,
                exclusive_gpu=True, progress=progress,
            )
            if calibration["status"] != "validated":
                raise PreparationError(calibration["status"], calibration["reason"],
                                       decision_key=lookup.key, evidence=calibration)
        prepared = dispatcher.acquire(context)
        candidate = next(c for c in context.candidates if c.id == prepared.selected_id)
        if isinstance(candidate, StockRoute):
            groups, mode, stock_mode = (), prepared.prepared.record.mode, candidate.stock_mode
        else:
            stages = context.captured.description.stages
            groups = tuple(tuple(stage.name for stage in stages if set(stage.op_ids).issubset(group))
                           for group in candidate.partition.groups)
            mode, stock_mode = candidate.mode, None
        return PreparedModel(prepared, dispatcher, get_ident(), lookup.status, groups, mode,
                             len(dispatcher.registry.entries), prepared.decision_key, calibration,
                             stock_mode)
    except BaseException:
        dispatcher.close()
        raise
