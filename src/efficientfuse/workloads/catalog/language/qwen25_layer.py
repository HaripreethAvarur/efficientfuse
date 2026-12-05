"""Qwen2.5-0.5B: one complete decoder layer (prefill)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "Qwen/Qwen2.5-0.5B"

WORKLOAD = Workload(
    formula="Decoder layer: RMSNorm -> attention (q/k/v bias) -> +res -> RMSNorm -> SwiGLU -> +res",
    source=f"{MODEL}: model.layers.0",
    build=lambda batch, seq: models.huggingface_with_rope(
        MODEL, "model.layers.0", batch=batch, seq=seq
    ),
    call=lambda layer, hidden_states: layer(
        hidden_states,
        position_embeddings=(layer.rope_cos, layer.rope_sin),
        attention_mask=None,
    ),
    inputs=lambda batch, seq: {"hidden_states": (batch, seq, 896)},
    cases={"t256": {"batch": 1, "seq": 256}, "prefill_b4_s512": {"batch": 4, "seq": 512}},
    stages=[
        ("attention", "input_layernorm"),
        ("norm", "post_attention_layernorm"),
        ("gate_up", "mlp.gate_proj"),
        ("down", "mlp.down_proj"),
        ("residual", "@add"),
    ],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    case_overrides={
        "t256": {
            "gemm_backend": "fuse_epilogue",
            "relax_triton": True,
            "stages": [
                ("attention", "input_layernorm"),
                ("norm", "post_attention_layernorm"),
                ("gate_up", "mlp.gate_proj"),
                ("down", "mlp.down_proj"),
                ("residual", "@add"),
            ],
        },
    },
    check_case={"batch": 1, "seq": 8},
    why="The most widely deployed small LLM family; same RMSNorm/residual structure as "
    "SmolLM2 with biased projections.",
)
