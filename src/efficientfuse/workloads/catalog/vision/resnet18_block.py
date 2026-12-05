"""ResNet-18: one basic residual block (two 3x3 convolutions, BatchNorm, ReLU, residual add)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="relu(bn2(conv2(relu(bn1(conv1(x))))) + x), 64 channels at 56x56",
    source="torchvision resnet18 (ImageNet): layer1.0",
    build=lambda batch: models.torchvision("resnet18", "layer1.0"),
    inputs=lambda batch: {"x": (batch, 64, 56, 56)},
    cases={"b8": {"batch": 8}, "b128": {"batch": 128}},
    stages=[("conv1", "conv1"), ("bn1+relu", "bn1"), ("conv2", "conv2"), ("bn2+add+relu", "bn2")],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    case_overrides={
        "b8": {
            "gemm_backend": "fuse_epilogue",
            "relax_triton": True,
        },
    },
    check_case={"batch": 1},
    why="BatchNorm+ReLU are elementwise epilogues on large feature maps; where they are fused "
    "decides how many times each map crosses memory.",
)
