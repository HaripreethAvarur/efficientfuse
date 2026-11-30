"""BERT-base: one complete encoder layer (self-attention, feed-forward, residuals, LayerNorm)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="BERT-base encoder layer: attention + add&LayerNorm + GELU FFN + add&LayerNorm",
    source="google-bert/bert-base-uncased: encoder.layer.0",
    build=lambda batch, seq: models.huggingface("google-bert/bert-base-uncased", "encoder.layer.0"),
    inputs=lambda batch, seq: {"hidden_states": (batch, seq, 768)},
    cases={"b8_s128": {"batch": 8, "seq": 128}, "b32_s512": {"batch": 32, "seq": 512}},
    stages=[
        ("attention", "attention.self"),
        ("attn_out+norm", "attention.output"),
        ("ffn_up+gelu", "intermediate"),
        ("ffn_down+norm", "output"),
    ],
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1, "seq": 16},
    why="Each residual add + LayerNorm reads its input twice (mean/variance, normalize); "
    "fusing it with the projection before it can force a recompute.",
)
