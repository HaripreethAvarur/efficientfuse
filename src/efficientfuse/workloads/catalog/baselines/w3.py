"""W3: residual add, LayerNorm (no affine), GELU."""

import torch.nn.functional as F

from efficientfuse.workloads.registry import Workload, matrix_cases


def build(n):
    def w3(x, residual):
        return F.gelu(F.layer_norm(x + residual, (n,)))

    return w3


WORKLOAD = Workload(
    formula="gelu(layer_norm(x + residual))",
    inputs=lambda m, n: {"x": (m, n), "residual": (m, n)},
    build=lambda m, n: build(n),
    cases=matrix_cases((32, 1024), (4096, 4096)),
    why="The row reduction in LayerNorm changes how fused work is split across the GPU.",
)
