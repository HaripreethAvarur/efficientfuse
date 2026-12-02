"""GPT-2: one complete transformer block (prefill)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="Block: LayerNorm -> causal attention -> +res -> LayerNorm -> GELU MLP -> +res",
    source="openai-community/gpt2: h.0",
    build=lambda batch, seq: models.huggingface("openai-community/gpt2", "h.0"),
    inputs=lambda batch, seq: {"hidden_states": (batch, seq, 768)},
    cases={"t256": {"batch": 1, "seq": 256}, "prefill_b4_s512": {"batch": 4, "seq": 512}},
    stages=[
        ("attn+norm", "ln_1"),
        ("fc1", "mlp.c_fc"),
        ("act", "mlp.act"),
        ("fc2", "mlp.c_proj"),
        ("residual", "@add"),
    ],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1, "seq": 8},
    why="Pre-norm block: each LayerNorm feeds a GEMM and its input is also the residual.",
)
