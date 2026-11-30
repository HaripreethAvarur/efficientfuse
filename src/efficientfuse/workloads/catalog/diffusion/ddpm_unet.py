"""DDPM (CIFAR-10): the complete U-Net forward pass for one denoising timestep."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "google/ddpm-cifar10-32"

WORKLOAD = Workload(
    formula="Full U-Net (35.7M parameters): noise prediction for one timestep, 32x32 images",
    source=f"{MODEL}: UNet2DModel",
    build=lambda batch: models.diffusers("UNet2DModel", MODEL),
    call=lambda unet, sample, timestep: unet(sample, timestep),
    inputs=lambda batch: {"sample": (batch, 3, 32, 32), "timestep": (batch,)},
    int_inputs=("timestep",),
    cases={"b16": {"batch": 16}, "b128": {"batch": 128}},
    stages=[
        ("embed+conv_in", "time_proj"),
        ("down", "down_blocks.0"),
        ("mid", "mid_block"),
        ("up_low_res", "up_blocks.0"),
        ("up_high_res+out", "up_blocks.2"),
    ],
    dtype="bfloat16",
    rtol=5e-2,
    atol=5e-2,
    check_case={"batch": 1},
    why="End to end: image generation repeats this network for every timestep, so any energy "
    "saved per call is multiplied by the number of steps.",
)
