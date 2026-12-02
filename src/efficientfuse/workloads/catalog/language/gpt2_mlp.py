"""GPT-2: one feed-forward block with the tanh-approximated GELU."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="MLP: c_proj(gelu_tanh(c_fc(x))), 768 -> 3072 -> 768",
    source="openai-community/gpt2: h.0.mlp",
    build=lambda batch, seq: models.huggingface("openai-community/gpt2", "h.0.mlp"),
    inputs=lambda batch, seq: {"hidden_states": (batch, seq, 768)},
    cases={
        "decode_b32": {"batch": 32, "seq": 1},
        "t256": {"batch": 1, "seq": 256},
        "t1024": {"batch": 2, "seq": 512},
    },
    stages=1,  # c_fc, act, c_proj
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1, "seq": 8},
    why="GELU-tanh is eight elementwise ops on the widest activation of the block; where it is "
    "fused decides how often that 4x-wide tensor crosses memory.",
)
