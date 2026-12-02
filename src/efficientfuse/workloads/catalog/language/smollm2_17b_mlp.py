"""SmolLM2-1.7B: the MLP half of a decoder layer, h + down(silu(gate(n)) * up(n)), n = RMSNorm(h)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "HuggingFaceTB/SmolLM2-1.7B"

WORKLOAD = Workload(
    formula="h + down_proj(silu(gate_proj(n)) * up_proj(n)), n = RMSNorm(h), 2048 -> 8192 -> 2048",
    source=f"{MODEL}: model.layers.0 (post_attention_layernorm + mlp + residual)",
    build=lambda tokens: models.mlp_half(MODEL, "model.layers.0"),
    inputs=lambda tokens: {"hidden_states": (1, tokens, 2048)},
    cases={"t32": {"tokens": 32}, "t256": {"tokens": 256}, "t1024": {"tokens": 1024}},
    stages=[
        ("norm", "post_attention_layernorm"),
        ("gate_up", "mlp.gate_proj"),
        ("down", "mlp.down_proj"),
        ("residual", "@add"),
    ],
    gemm_backend="fuse_epilogue",
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"tokens": 8},
    why="A fused group compiles its GEMM as a Triton kernel with the neighbouring ops in its "
    "epilogue; a GEMM alone stays on cuBLAS. For the large-K down projection the cheap residual "
    "add saves little, so whether fusing it pays off depends on the token count.",
)
