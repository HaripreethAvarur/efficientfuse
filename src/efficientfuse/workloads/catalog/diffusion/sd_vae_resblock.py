"""Stable Diffusion VAE decoder: one residual block at 64x64 with 512 channels."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "stabilityai/sd-vae-ft-mse"

WORKLOAD = Workload(
    formula="ResBlock: x + conv(silu(GN(conv(silu(GN(x)))))), 512 ch at 64x64",
    source=f"{MODEL}: decoder.up_blocks.0.resnets.0",
    build=lambda batch: models.diffusers("AutoencoderKL", MODEL, "decoder.up_blocks.0.resnets.0"),
    call=lambda block, input_tensor: block(input_tensor, None),
    inputs=lambda batch: {"input_tensor": (batch, 512, 64, 64)},
    cases={"b1": {"batch": 1}, "b4": {"batch": 4}},
    stages=[
        ("norm1+silu", "norm1"),
        ("conv1", "conv1"),
        ("norm2+silu", "norm2"),
        ("conv2+add", "conv2"),
    ],
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1},
    why="The heaviest GroupNorm workload here (2M elements per image per norm): the cost of "
    "re-reading versus storing normalized activations is largest.",
)
