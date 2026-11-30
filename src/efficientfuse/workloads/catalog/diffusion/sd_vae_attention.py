"""Stable Diffusion VAE decoder: the mid-block self-attention over 64x64 = 4096 tokens."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "stabilityai/sd-vae-ft-mse"

WORKLOAD = Workload(
    formula="x + to_out(SDPA(to_q, to_k, to_v of GroupNorm(x))), 512 ch, 4096 tokens",
    source=f"{MODEL}: decoder.mid_block.attentions.0",
    build=lambda batch: models.diffusers("AutoencoderKL", MODEL, "decoder.mid_block.attentions.0"),
    inputs=lambda batch: {"hidden_states": (batch, 512, 64, 64)},
    cases={"b1": {"batch": 1}, "b4": {"batch": 4}},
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
    why="Single-head attention with 4096 tokens: the projections and the residual add move "
    "large activations around one big attention kernel.",
)
