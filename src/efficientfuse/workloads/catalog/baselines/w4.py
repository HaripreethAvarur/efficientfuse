"""W4: fan-out. h = x + bias feeds both a row mean and the final subtraction."""

from efficientfuse.workloads.registry import Workload, matrix_cases


def w4(x, bias):
    h = x + bias
    return h - h.mean(dim=-1, keepdim=True)


WORKLOAD = Workload(
    formula="h = x + bias; h - h.mean(-1, keepdim=True)",
    inputs=lambda m, n: {"x": (m, n), "bias": (n,)},
    build=lambda m, n: w4,
    cases=matrix_cases((256, 4096), (4096, 4096)),
    why="Full fusion may reload or recompute h for its second use; a split stores it once.",
)
