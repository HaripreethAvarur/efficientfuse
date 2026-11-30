"""SmolLM2-135M (Llama architecture): self-attention with rotary embeddings (prefill)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "HuggingFaceTB/SmolLM2-135M"

WORKLOAD = Workload(
    formula="Attention: q/k/v proj -> RoPE -> SDPA (causal, GQA) -> o_proj",
    source=f"{MODEL}: model.layers.0.self_attn",
    build=lambda batch, seq: models.huggingface_with_rope(
        MODEL, "model.layers.0.self_attn", batch=batch, seq=seq
    ),
    call=lambda attn, hidden_states: attn(
        hidden_states,
        position_embeddings=(attn.rope_cos, attn.rope_sin),
        attention_mask=None,
    ),
    inputs=lambda batch, seq: {"hidden_states": (batch, seq, 576)},
    cases={
        "prefill_b4_s512": {"batch": 4, "seq": 512},
        "prefill_b1_s2048": {"batch": 1, "seq": 2048},
    },
    stages=[
        ("qkv_proj", "q_proj"),
        ("rope", "@mul"),
        ("attention", "@scaled_dot_product_attention"),
        ("o_proj", "o_proj"),
    ],
    dtype="bfloat16",
    # Attention on un-normalized inputs is sharp, so compiled vs eager bf16 SDPA rounding gives a
    # relative L2 error near 1.9e-2 (5e-3 for the full layer, which normalizes first); allow 4e-2.
    rtol=4e-2,
    atol=4e-2,
    check_case={"batch": 1, "seq": 8},
    why="RoPE is a chain of cheap elementwise ops on q and k; fusing it into the projections "
    "or keeping it separate changes memory traffic around the attention kernel.",
)
