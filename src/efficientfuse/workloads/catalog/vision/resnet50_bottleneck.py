"""ResNet-50: one bottleneck block with a projection shortcut."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="1x1 conv -> 3x3 conv -> 1x1 conv (each + BN, ReLU) + projected shortcut, 64->256 ch",
    source="torchvision resnet50 (ImageNet): layer1.0",
    build=lambda batch: models.torchvision("resnet50", "layer1.0"),
    inputs=lambda batch: {"x": (batch, 64, 56, 56)},
    cases={"b32": {"batch": 32}},
    stages=[
        ("conv1+bn+relu", "conv1"),
        ("conv2", "conv2"),
        ("bn2+relu", "bn2"),
        ("conv3+bn", "conv3"),
        ("shortcut+add+relu", "downsample"),
    ],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1},
    why="Two branches (main path and projection shortcut) meet in the final add + ReLU.",
)
