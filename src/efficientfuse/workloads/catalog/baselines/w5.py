"""W5: expensive pointwise feeding a multi-pass reduction: softmax(gelu(x + bias))."""

import torch
import torch.nn.functional as F

from efficientfuse.workloads.registry import Workload, matrix_cases


def w5(x, bias):
    return torch.softmax(F.gelu(x + bias), -1)


WORKLOAD = Workload(
    formula="softmax(gelu(x + bias), -1)",
    inputs=lambda m, n: {"x": (m, n), "bias": (n,)},
    build=lambda m, n: w5,
    cases=matrix_cases((32, 1024), (64, 131072)),
    why=(
        "With rows too long to stay on chip, full fusion recomputes gelu(x + bias) "
        "in every softmax pass."
    ),
)
