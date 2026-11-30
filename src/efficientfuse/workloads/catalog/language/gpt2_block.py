"""GPT-2: one complete transformer block (prefill)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="Block: LayerNorm -> causal attention -> +res -> LayerNorm -> GELU MLP -> +res",
    source="openai-community/gpt2: h.0",
    build=lambda batch, seq: models.huggingface("openai-community/gpt2", "h.0"),
    inputs=lambda batch, seq: {"hidden_states": (batch, seq, 768)},
    cases={"prefill_b4_s512": {"batch": 4, "seq": 512}},
    stages=[("ln_1", "ln_1"), ("attention", "attn"), ("ln_2", "ln_2"), ("mlp", "mlp")],
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1, "seq": 8},
    why="Pre-norm block: each LayerNorm feeds a GEMM and its input is also the residual.",
)
