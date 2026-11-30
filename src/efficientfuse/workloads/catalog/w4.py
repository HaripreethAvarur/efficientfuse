"""W4: fan-out. h = x + bias feeds both a row mean and the final subtraction."""

from efficientfuse.workloads.registry import Workload


def w4(x, bias):
    h = x + bias
    return h - h.mean(dim=-1, keepdim=True)


WORKLOAD = Workload(
    formula="h = x + bias; h - h.mean(-1, keepdim=True)",
    inputs=lambda m, n: {"x": (m, n), "bias": (n,)},
    build=lambda n: w4,
    shapes=((256, 4096), (4096, 4096)),
    why="Full fusion may reload or recompute h for its second use; a split stores it once.",
)
