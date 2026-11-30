"""Workload catalog. Each workload is one file in workloads/catalog/; adding a file adds a workload.

A catalog file defines WORKLOAD = Workload(...). The file name is the workload name: w1.py is run
with `python main.py run w1` and its results go to results/w1/.
"""

from dataclasses import dataclass
import importlib
from pathlib import Path
import re
from typing import Callable

from .specs import TensorSpec, WorkloadSpec

CATALOG = Path(__file__).with_name("catalog")


@dataclass(frozen=True)
class Workload:
    formula: str  # one line, shown in the results tables
    inputs: Callable  # (m, n) -> {"x": (m, n), "bias": (n,)}; keys = the function's arguments
    build: Callable  # n -> function(**inputs) that returns one tensor; n is the row width
    shapes: tuple  # default [M, N] shapes measured by `python main.py <name>`
    gemm_backend: str = "default"  # matmul policy (default = cuBLAS); see compiler/inductor.py
    rtol: float = 1e-5  # every grouping must match eager PyTorch within these tolerances
    atol: float = 1e-5
    why: str = ""  # the hypothesis: why splitting might beat full fusion here


def natural_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def workload_names():
    """Names come from file names, so listing workloads never imports PyTorch."""
    return tuple(
        sorted(
            (p.stem for p in CATALOG.glob("*.py") if not p.stem.startswith("_")), key=natural_key
        )
    )


def get_definition(name):
    if name not in workload_names():
        raise ValueError(f"Unknown workload {name!r}; available: {', '.join(workload_names())}")
    definition = getattr(
        importlib.import_module(f"efficientfuse.workloads.catalog.{name}"), "WORKLOAD", None
    )
    if not isinstance(definition, Workload):
        raise TypeError(f"workloads/catalog/{name}.py must define WORKLOAD = Workload(...)")
    return definition


def get_workload(name, *, n):
    """The eager PyTorch function for row width n; every grouping is checked against it."""
    return get_definition(name).build(n)


def get_workload_spec(name, *, m, n, seed=0):
    inputs = get_definition(name).inputs(m, n)
    return WorkloadSpec(
        name=name,
        inputs=tuple(TensorSpec(key, tuple(shape)) for key, shape in inputs.items()),
        seed=seed,
    )
