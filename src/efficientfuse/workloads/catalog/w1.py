"""W1: bias add, ReLU, residual add. A pure elementwise chain (control case)."""

import torch

from efficientfuse.workloads.registry import Workload


def w1(x, bias, residual):
    return torch.relu(x + bias) + residual


WORKLOAD = Workload(
    formula="relu(x + bias) + residual",
    inputs=lambda m, n: {"x": (m, n), "bias": (n,), "residual": (m, n)},
    build=lambda n: w1,
    shapes=((256, 1024), (4096, 4096)),
    why="Control: elementwise only, so full fusion should always win.",
)
