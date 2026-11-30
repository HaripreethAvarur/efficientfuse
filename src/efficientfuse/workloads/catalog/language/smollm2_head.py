"""SmolLM2-135M: final RMSNorm + language-model head (one decode step)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "HuggingFaceTB/SmolLM2-135M"

WORKLOAD = Workload(
    formula="Output head: lm_head(RMSNorm(hidden_states)) -> logits over 49,152 tokens",
    source=f"{MODEL}: model.norm + lm_head",
    build=lambda batch, seq: models.sequence(
        norm=models.huggingface(MODEL, "model.norm", auto_class="AutoModelForCausalLM"),
        lm_head=models.huggingface(MODEL, "lm_head", auto_class="AutoModelForCausalLM"),
    ),
    inputs=lambda batch, seq: {"hidden_states": (batch, seq, 576)},
    cases={"decode_b1": {"batch": 1, "seq": 1}, "decode_b32": {"batch": 32, "seq": 1}},
    stages=1,  # norm, lm_head
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    why="A tiny normalization in front of the largest GEMM of the model; fusing them can "
    "change the GEMM implementation.",
)
