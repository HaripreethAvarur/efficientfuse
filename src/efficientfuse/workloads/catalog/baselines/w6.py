"""W6: transformer MLP entry, five operations: residual add, LayerNorm, matmul, bias add, GELU."""

import torch.nn.functional as F

from efficientfuse.workloads.registry import Workload, matrix_cases


def build(n):
    def w6(x, residual, weight, bias):
        return F.gelu(F.layer_norm(x + residual, (n,)) @ weight + bias)

    return w6


WORKLOAD = Workload(
    formula="gelu(layer_norm(x + residual) @ weight + bias)",
    inputs=lambda m, n: {"x": (m, n), "residual": (m, n), "weight": (n, n), "bias": (n,)},
    build=lambda m, n: build(n),
    cases=matrix_cases((64, 4096), (512, 4096)),
    gemm_backend="fuse_epilogue",
    rtol=1e-4,
    atol=1e-3,
    why="The best plan may fuse one region (add + LayerNorm) and cut another (GEMM | epilogue).",
)
