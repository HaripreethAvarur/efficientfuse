"""MobileNetV2: one inverted residual block (expand, depthwise 3x3, project, residual)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="x + project(relu6(bn(dw3x3(relu6(bn(expand1x1(x))))))), 24->144->24 ch at 56x56",
    source="torchvision mobilenet_v2 (ImageNet): features.3",
    build=lambda batch: models.torchvision("mobilenet_v2", "features.3"),
    inputs=lambda batch: {"x": (batch, 24, 56, 56)},
    cases={"b32": {"batch": 32}},
    stages=[
        ("expand_conv", "conv.0.0"),
        ("expand_bn+relu6", "conv.0.1"),
        ("dw_conv", "conv.1.0"),
        ("dw_bn+relu6", "conv.1.1"),
        ("project+add", "conv.2"),
    ],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1},
    why="The 6x-expanded activation is the largest tensor in the block and is memory-bound; "
    "its BN+ReLU6 epilogues are the fusion decision.",
)
