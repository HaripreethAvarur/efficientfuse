"""Qwen2.5-0.5B: one SwiGLU feed-forward block (896 -> 4864 -> 896)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "Qwen/Qwen2.5-0.5B"

WORKLOAD = Workload(
    formula="SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x))",
    source=f"{MODEL}: model.layers.0.mlp",
    build=lambda batch, seq: models.huggingface(
        MODEL, "model.layers.0.mlp", auto_class="AutoModelForCausalLM"
    ),
    inputs=lambda batch, seq: {"x": (batch, seq, 896)},
    cases={"decode_b32": {"batch": 32, "seq": 1}, "prefill_b4_s512": {"batch": 4, "seq": 512}},
    stages=1,  # gate_proj, act_fn, up_proj, mul, down_proj
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1, "seq": 8},
    why="Same SwiGLU structure as SmolLM2 at a 5.4x wider intermediate size.",
)
