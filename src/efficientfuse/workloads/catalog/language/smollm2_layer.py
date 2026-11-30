"""SmolLM2-135M (Llama architecture): one complete decoder layer (prefill)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "HuggingFaceTB/SmolLM2-135M"

WORKLOAD = Workload(
    formula="Decoder layer: RMSNorm -> attention -> +res -> RMSNorm -> SwiGLU MLP -> +res",
    source=f"{MODEL}: model.layers.0",
    build=lambda batch, seq: models.huggingface_with_rope(
        MODEL, "model.layers.0", batch=batch, seq=seq
    ),
    call=lambda layer, hidden_states: layer(
        hidden_states,
        position_embeddings=(layer.rope_cos, layer.rope_sin),
        attention_mask=None,
    ),
    inputs=lambda batch, seq: {"hidden_states": (batch, seq, 576)},
    cases={"prefill_b4_s512": {"batch": 4, "seq": 512}},
    stages=[
        ("attn_norm", "input_layernorm"),
        ("attention", "self_attn"),
        ("mlp_norm", "post_attention_layernorm"),
        ("mlp", "mlp"),
    ],
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1, "seq": 8},
    why="RMSNorm is a row reduction whose input is also the residual; fusing the norm into "
    "neighbouring stages can recompute or re-read the residual stream.",
)
