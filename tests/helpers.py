"""Shortcuts for tests that exercise the pipeline on workload W1 (relu(x + bias) + residual)."""

from efficientfuse.workloads.catalog.baselines.w1 import w1 as workload_w1  # noqa: F401
from efficientfuse.workloads.registry import get_workload_spec


def w1_spec(m=32, n=256, *, seed=0):
    return get_workload_spec("w1", f"{m}x{n}", seed=seed)


def capture_w1(m=32, n=256):
    """Captured W1 graph for an [m, n] input (graphs are specialized to their input shapes)."""
    from efficientfuse.graph.capture import capture_graph
    from efficientfuse.workloads.inputs import make_inputs

    return capture_graph(workload_w1, make_inputs(w1_spec(m, n)))
