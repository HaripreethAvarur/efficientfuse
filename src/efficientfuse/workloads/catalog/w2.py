"""W2: linear + GELU (matmul, bias add, GELU)."""

import torch.nn.functional as F

from efficientfuse.workloads.registry import Workload


def w2(x, weight, bias):
    return F.gelu(x @ weight + bias)


WORKLOAD = Workload(
    formula="gelu(x @ weight + bias)",
    inputs=lambda m, n: {"x": (m, n), "weight": (n, n), "bias": (n,)},
    build=lambda n: w2,
    shapes=((128, 4096), (4096, 4096)),
    rtol=1e-4,
    atol=1e-3,
    why="Fusing the epilogue into the matmul can force a slower GEMM than cuBLAS.",
)
