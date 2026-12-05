"""Calibration and dispatch support for the unified public prepare API."""

from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
import uuid

from efficientfuse.compiler.inspect import profile_executor, summarize_kernel_trace
from efficientfuse.execution.buffers import synchronize
from efficientfuse.execution.prepare import ExecutionRecord, PreparedExecution
from efficientfuse.measurement.baseline import EagerExecutor
from efficientfuse.measurement.correctness import check_correctness
from efficientfuse.measurement.energy import NvmlEnergyMeter
from efficientfuse.measurement.environment import environment_report
from efficientfuse.measurement.runner import MeasurementCandidate
from efficientfuse.records import fingerprint, portable
from .cache import DecisionCache, write_json_atomic
from .calibrate import benchmark_context
from .identity import stable_environment
from .unified_selection import RULE, VALIDATION_ROUNDS, freeze, report_rows, validate_unified

STOCK_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")


@dataclass(frozen=True)
class StockRoute:
    stock_mode: str
    options: dict

    @property
    def id(self):
        return "stock_" + self.stock_mode.replace("-", "_")

    def to_dict(self):
        return {"id": self.id, "stock_mode": self.stock_mode, "options": self.options}


class StockExecutor(EagerExecutor):
    def __init__(self, workload, inputs, mode):
        super().__init__(workload, inputs)
        self.stock_mode = mode

    def run(self, inputs):
        import torch

        if self.stock_mode in ("reduce-overhead", "max-autotune"):
            torch.compiler.cudagraph_mark_step_begin()
        return super().run(inputs)


def prepare_stock(context, route, path):
    """Compile the original caller workload, with native stock Dynamo/Inductor behavior."""
    import json
    import torch

    record = ExecutionRecord(route.id, context.captured.description.fingerprint, "launch", 1)
    executor = None
    start = perf_counter()
    try:
        if torch._dynamo.config.suppress_errors:
            raise RuntimeError("Stock comparison requires Dynamo compiler errors to remain visible")
        options = torch._inductor.list_mode_options(mode=route.stock_mode)
        if options != route.options:
            raise RuntimeError("Installed stock mode options changed after specialization")
        dynamo = torch._dynamo.utils.counters
        compiled_before = dynamo["stats"]["unique_graphs"]
        breaks_before = dynamo["graph_break"].copy()
        record.failure_stage = "compilation"
        compiled = torch.compile(context.workload, backend="inductor", mode=route.stock_mode)
        inputs = context.ensure_inputs()
        executor = StockExecutor(compiled, inputs, route.stock_mode)
        for _ in range(context.config.warmup_iterations):
            executor.run(inputs)
        synchronize(executor.device)
        record.device = str(executor.device)
        record.buffers = executor.contract.to_dict()
        record.failure_stage = "correctness"
        record.correctness = check_correctness(executor, context.workload, inputs,
                                              rtol=context.config.rtol, atol=context.config.atol)
        record.failure_stage = "profiling"
        trace = Path(path) / "stock-mode.json"
        evidence = profile_executor(executor, inputs, trace)
        if evidence.graph_launch_api_events:
            executor.mode = record.mode = "graph"
            evidence = summarize_kernel_trace(json.loads(trace.read_text()), mode="graph",
                                              device_index=executor.device.index)
            evidence.trace_path = str(trace.resolve())
        record.compilation = {
            "backend": "inductor", "mode": route.stock_mode, "options": options,
            "fullgraph": None, "dynamic": None, "explicit_replay": False,
            "torch_version": str(torch.__version__), "cuda_build": torch.version.cuda,
            "observed_execution": "graph_or_mixed" if executor.mode == "graph" else "ordinary",
            "dynamo_graphs_compiled": dynamo["stats"]["unique_graphs"] - compiled_before,
            "graph_breaks": dict(dynamo["graph_break"] - breaks_before),
            "inductor_counters": dict(dynamo["inductor"]),
        }
        record.profiling = evidence.to_dict()
        if record.compilation["dynamo_graphs_compiled"] <= 0:
            raise RuntimeError("Stock mode produced no compiled Dynamo graph")
        if record.correctness["status"] != "passed" or evidence.replay_check != "passed":
            raise RuntimeError(evidence.reason or "Stock correctness or execution-mode verification failed")
        record.setup_seconds["total"] = perf_counter() - start
        record.status, record.failure_stage, record.ready_for_gpu_measurement = "ready", None, True
        return PreparedExecution(record, executor)
    except Exception as error:
        if executor is not None:
            executor.close()
        record.status = "failed"
        record.reason = f"{type(error).__name__}: {error}"
        record.setup_seconds["total"] = perf_counter() - start
        return PreparedExecution(record)


@dataclass
class _Lease(PreparedExecution):
    def close(self):
        # Only the calibration owns the stock executor; the measurement runner closes each lease.
        pass


class UnifiedContext:
    def __init__(self, planner):
        import torch

        self.planner = planner
        self.stock = {route.id: route for route in (
            StockRoute(mode, torch._inductor.list_mode_options(mode=mode)) for mode in STOCK_MODES
        )}
        self.identity = {**planner.identity, "candidates": [
            *planner.identity["candidates"], *(route.to_dict() for route in self.stock.values())
        ], "policy": {**planner.identity["policy"], "latency_tolerance": 0.05,
                      "validation": "freeze each family before fresh full-set validation",
                      "unified_rule": RULE, "screen_rounds": planner.config.rounds,
                      "validation_rounds": VALIDATION_ROUNDS, "retry_short_windows": True}}
        self.candidates = (*planner.candidates, *self.stock.values())
        self.stock_pool = None

    def __getattr__(self, name):
        return getattr(self.planner, name)

    @property
    def key(self):
        return fingerprint(self.identity)

    @property
    def metadata(self):
        return {**self.planner.metadata, "planner_identity": self.identity, "planner_key": self.key}

    @property
    def config(self):
        return self.planner.config if not self._validating else replace(
            self.planner.config, rounds=VALIDATION_ROUNDS
        )

    _validating = False

    def prepare_candidate(self, candidate_id, path, *, profile=False):
        if candidate_id not in self.stock:
            return self.planner.prepare_candidate(candidate_id, path, profile=profile)
        route = self.stock[candidate_id]
        if self.stock_pool is None:
            return prepare_stock(self, route, path)
        if candidate_id not in self.stock_pool:
            self.stock_pool[candidate_id] = prepare_stock(self, route, path)
        prepared = self.stock_pool[candidate_id]
        return _Lease(replace(prepared.record, setup_seconds=dict(prepared.record.setup_seconds)),
                      prepared.executor)

    def measurement_candidates(self):
        return tuple(MeasurementCandidate(
            c.id, lambda path, cid=c.id: self.prepare_candidate(cid, path), metadata=c.to_dict()
        ) for c in self.candidates)


def calibrate_unified(context, *, output_dir, cache_dir, exclusive_gpu, progress=None):
    """Screen once, persist the frozen pair, validate once, and publish a portable decision."""
    directory = Path(output_dir) / f"{context.key[:12]}_{uuid.uuid4().hex[:8]}"
    initial_path, fresh_path = directory / "initial.json", directory / "validation.json"
    decision_path = directory / "decision.json"
    result = {"status": "pending", "planner_key": context.key, "selected_id": None,
              "initial_report": str(initial_path.resolve()),
              "validation_report": str(fresh_path.resolve()),
              "decision_path": str(decision_path.resolve()), "cache_written": False}
    write_json_atomic(decision_path, result)
    device = next(iter(context.ensure_inputs().values())).device
    meter = NvmlEnergyMeter.open(device, exclusive_gpu=exclusive_gpu)
    context.stock_pool = {}
    try:
        synchronize(device)
        start, energy = perf_counter(), meter.read_mj()
        initial = benchmark_context(context, initial_path, exclusive_gpu=exclusive_gpu,
                                    progress=progress, retry_short_windows=True)
        try:
            result["selection"] = freeze(report_rows(initial))
        except ValueError as error:
            result["selection"] = {"status": "incomplete", "reason": str(error)}
        write_json_atomic(decision_path, result)
        if progress:
            progress(f"Frozen routes: {result['selection'].get('picks')}; starting fresh full-set validation")
        fresh_environment = environment_report(context.config.device, exclusive_gpu=exclusive_gpu)
        if stable_environment(fresh_environment) != context.identity["environment"]:
            result.update(status="incomplete", verdict="incomplete",
                          reason="GPU environment changed after screening")
        else:
            context.environment = fresh_environment
            context._validating = True
            fresh = benchmark_context(context, fresh_path, validation=True, exclusive_gpu=exclusive_gpu,
                                      progress=progress, retry_short_windows=True)
            validation = validate_unified(initial, fresh)
            result.update(status=validation["status"], reason=validation["reason"],
                          verdict=validation["verdict"], selected_id=validation["selected_id"],
                          validation=validation)
            if validation["status"] == "validated":
                DecisionCache(cache_dir).store(context.identity, initial, fresh)
                result["cache_written"] = True
        synchronize(device)
        result["calibration_cost"] = {"seconds": perf_counter() - start,
                                      "gpu_energy_j": (meter.read_mj() - energy) / 1000}
    finally:
        context._validating = False
        try:
            for prepared in context.stock_pool.values():
                prepared.close()
        finally:
            context.stock_pool = None
            meter.close()
    write_json_atomic(decision_path, result)
    return portable(result)
