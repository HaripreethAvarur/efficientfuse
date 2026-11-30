"""Shortcuts for tests that exercise the pipeline on workload W1."""

from efficientfuse.workloads.catalog.w1 import w1 as workload_w1  # noqa: F401
from efficientfuse.workloads.registry import get_workload_spec


def w1_spec(m=32, n=256, *, seed=0):
    return get_workload_spec("w1", m=m, n=n, seed=seed)
