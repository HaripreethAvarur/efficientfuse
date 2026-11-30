"""DDPM (CIFAR-10) U-Net: one self-attention block over a 16x16 feature map."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "google/ddpm-cifar10-32"

WORKLOAD = Workload(
    formula="x + to_out(SDPA(to_q, to_k, to_v of GroupNorm(x))), 256 ch, 256 tokens",
    source=f"{MODEL}: down_blocks.1.attentions.0",
    build=lambda batch: models.diffusers("UNet2DModel", MODEL, "down_blocks.1.attentions.0"),
    inputs=lambda batch: {"hidden_states": (batch, 256, 16, 16)},
    cases={"b16": {"batch": 16}, "b128": {"batch": 128}},
    stages=[
        ("group_norm", "group_norm"),
        ("qkv_proj", "to_q"),
        ("attention", "@scaled_dot_product_attention"),
        ("out_proj+residual", "to_out"),
    ],
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1},
    why="GroupNorm feeds three projections (fan-out) and the block input is the residual.",
)
