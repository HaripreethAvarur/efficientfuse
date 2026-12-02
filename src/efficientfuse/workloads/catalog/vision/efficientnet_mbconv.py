"""EfficientNet-B0: one MBConv block with squeeze-and-excitation."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="x + project(SE(dw3x3(expand(x)))); SE = x * sigmoid(fc2(silu(fc1(mean_hw(x)))))",
    source="torchvision efficientnet_b0 (ImageNet): features.2.1",
    build=lambda batch: models.torchvision("efficientnet_b0", "features.2.1"),
    inputs=lambda batch: {"input": (batch, 24, 56, 56)},
    cases={"b32": {"batch": 32}},
    stages=[
        ("expand", "block.0"),
        ("dw_conv", "block.1.0"),
        ("dw_bn+silu", "block.1.1"),
        ("squeeze_excite", "block.2"),
        ("project+add", "block.3"),
    ],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    # Squeeze-excite rescales every pixel by a value computed from a bf16 mean, so compiled and
    # eager results differ more than elsewhere (relative L2 1.5e-2 measured); allow 3e-2.
    rtol=3e-2,
    atol=3e-2,
    check_case={"batch": 1},
    why="Squeeze-excite is fan-out through a global reduction: the depthwise output feeds both "
    "a spatial mean and the final rescale, so full fusion may re-read or recompute it.",
)
