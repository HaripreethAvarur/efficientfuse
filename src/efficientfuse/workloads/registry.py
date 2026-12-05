"""Workload catalog: one file per workload under workloads/catalog/<group>/.

A catalog file defines WORKLOAD = Workload(...). The file name is the workload name (bert_layer.py
is run with `python main.py run bert_layer`, and its results go to results/bert_layer/), and the
folder is its group (baselines, language, vision, speech, diffusion).
"""

from dataclasses import dataclass, field, replace
import importlib
from pathlib import Path
import re
from typing import Callable

from .specs import TensorSpec, WorkloadSpec

CATALOG = Path(__file__).with_name("catalog")


@dataclass(frozen=True)
class Workload:
    formula: str  # one line, shown in the results tables
    build: Callable  # (**case) -> nn.Module or function called with the inputs by name
    inputs: Callable  # (**case) -> {name: shape}; floating inputs use `dtype`, see `int_inputs`
    cases: dict  # label -> case parameters, e.g. {"b8_s128": {"batch": 8, "seq": 128}}
    stages: object = None  # None: one per operation; int: submodule depth; [(name, start), ...]
    call: Callable | None = None  # (model, **inputs) -> output, when the model needs extra args
    dtype: str = "float32"  # floating-point inputs and weights
    int_inputs: tuple = ()  # names of integer inputs (e.g. diffusion timesteps)
    rtol: float = 1e-5  # every grouping must match eager PyTorch within these tolerances
    atol: float = 1e-5
    gemm_backend: str = "default"  # matmul policy (default = cuBLAS); see compiler/inductor.py
    source: str = ""  # where the layer comes from, e.g. "google-bert/bert-base-uncased: layer 0"
    why: str = ""  # the hypothesis: why splitting might beat full fusion here
    check_case: dict = field(default_factory=dict)  # smaller case for the CPU check, if needed
    replay_input_refresh: str = "on_change"
    relax_triton: bool = False  # Accepted in older catalog definitions; no policy effect.
    case_overrides: dict = field(default_factory=dict)  # case-specific compiler policy or stages


def matrix_cases(*shapes):
    """Cases for [M, N] workloads: {"4096x4096": {"m": 4096, "n": 4096}, ...}."""
    return {f"{m}x{n}": {"m": m, "n": n} for m, n in shapes}


def natural_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def _files():
    files = [p for p in CATALOG.rglob("*.py") if not p.stem.startswith("_")]
    names = [p.stem for p in files]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise ValueError(f"Workload names must be unique across groups: {sorted(duplicates)}")
    return {p.stem: p for p in files}


GROUP_ORDER = ("baselines", "language", "vision", "speech", "diffusion")


def _group_rank(group):
    return (GROUP_ORDER.index(group), "") if group in GROUP_ORDER else (len(GROUP_ORDER), group)


def workload_names():
    """Names come from file names, so listing workloads never imports PyTorch."""
    files = _files()
    return tuple(sorted(files, key=lambda n: (_group_rank(files[n].parent.name), natural_key(n))))


def group_of(name):
    return _files()[name].parent.name


def groups():
    return tuple(dict.fromkeys(group_of(name) for name in workload_names()))


def get_definition(name, *, case=None):
    files = _files()
    if name not in files:
        raise ValueError(f"Unknown workload {name!r}; run `efficientfuse list`")
    module = f"efficientfuse.workloads.catalog.{files[name].parent.name}.{name}"
    definition = getattr(importlib.import_module(module), "WORKLOAD", None)
    if not isinstance(definition, Workload):
        raise TypeError(f"{files[name]} must define WORKLOAD = Workload(...)")
    if case in definition.case_overrides:
        return replace(definition, **definition.case_overrides[case])
    return definition


def case_params(name, case):
    """Parameters of a case label. Matrix workloads also accept any MxN label."""
    definition = get_definition(name)
    if case in definition.cases:
        return dict(definition.cases[case])
    match = re.fullmatch(r"(\d+)x(\d+)", case)
    first = next(iter(definition.cases.values()))
    if match and set(first) == {"m", "n"}:
        return {"m": int(match[1]), "n": int(match[2])}
    raise ValueError(f"{name} has no case {case!r}; cases: {', '.join(definition.cases)}")


def get_workload_spec(name, case, *, seed=0, params=None):
    definition = get_definition(name, case=case)
    params = params or case_params(name, case)
    inputs = tuple(
        TensorSpec(key, tuple(shape), "int64" if key in definition.int_inputs else definition.dtype)
        for key, shape in definition.inputs(**params).items()
    )
    return WorkloadSpec(name=name, inputs=inputs, seed=seed)


def get_workload(name, case, *, device="cpu", params=None):
    """The eager workload, ready to run: weights on `device` in the workload's dtype."""
    import torch

    from efficientfuse.graph.capture import bind

    definition = get_definition(name, case=case)
    model = definition.build(**(params or case_params(name, case)))
    if isinstance(model, torch.nn.Module):
        model = model.eval().to(device=device, dtype=getattr(torch, definition.dtype))
    return bind(model, definition.call)
