"""DDPM (CIFAR-10) U-Net: one residual block with timestep conditioning."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "google/ddpm-cifar10-32"

WORKLOAD = Workload(
    formula="ResBlock: conv(silu(GN(conv(silu(GN(x))) + temb))) + shortcut(x), 128->256 ch",
    source=f"{MODEL}: down_blocks.1.resnets.0",
    build=lambda batch: models.diffusers("UNet2DModel", MODEL, "down_blocks.1.resnets.0"),
    inputs=lambda batch: {"input_tensor": (batch, 128, 16, 16), "temb": (batch, 512)},
    cases={"b16": {"batch": 16}, "b128": {"batch": 128}},
    stages=[
        ("norm1+silu", "norm1"),
        ("conv1+temb", "conv1"),
        ("norm2+silu", "norm2"),
        ("conv2", "conv2"),
        ("shortcut+add", "conv_shortcut"),
    ],
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1},
    why="GroupNorm is a two-pass reduction over each group; fused with SiLU and the timestep "
    "add, the compiler may recompute its input instead of storing it.",
)
