"""FLAN-T5-small: one gated-GELU feed-forward sublayer with T5's RMS LayerNorm."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "google/flan-t5-small"

WORKLOAD = Workload(
    formula="T5 FF: x + wo(gelu(wi_0(rmsnorm(x))) * wi_1(rmsnorm(x)))",
    source=f"{MODEL}: encoder.block.0.layer.1",
    build=lambda batch, seq: models.huggingface(
        MODEL, "encoder.block.0.layer.1", auto_class="AutoModelForSeq2SeqLM"
    ),
    inputs=lambda batch, seq: {"hidden_states": (batch, seq, 512)},
    cases={"t256": {"batch": 1, "seq": 256}, "b8_s512": {"batch": 8, "seq": 512}},
    stages=[
        ("norm+gate", "layer_norm"),
        ("act", "DenseReluDense.act"),
        ("up", "DenseReluDense.wi_1"),
        ("down", "DenseReluDense.wo"),
        ("residual", "@add"),
    ],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1, "seq": 8},
    why="The normalized input feeds two GEMMs (fan-out) and the raw input is the residual.",
)
