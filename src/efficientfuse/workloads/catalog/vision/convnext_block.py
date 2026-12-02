"""ConvNeXt-Tiny: one block (depthwise 7x7, channels-last LayerNorm, inverted MLP, LayerScale)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="x + gamma * fc2(gelu(fc1(LayerNorm(dw7x7(x))))), 96 ch at 56x56",
    source="torchvision convnext_tiny (ImageNet): features.1.0",
    build=lambda batch: models.torchvision("convnext_tiny", "features.1.0"),
    inputs=lambda batch: {"input": (batch, 96, 56, 56)},
    cases={"b32": {"batch": 32}},
    stages=[
        ("dwconv", "block.0"),
        ("norm+fc1", "block.2"),
        ("act", "block.4"),
        ("fc2", "block.5"),
        ("residual", "@mul"),
    ],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1},
    why="A modern CNN block built from transformer parts: permutes and a per-pixel LayerNorm "
    "between a convolution and two GEMMs.",
)
