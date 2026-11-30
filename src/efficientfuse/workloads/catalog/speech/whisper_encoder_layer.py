"""Whisper-tiny: one audio encoder layer over a 30-second window (1500 frames)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="Encoder layer: LN -> attention -> +res -> LN -> fc1 -> GELU -> fc2 -> +res",
    source="openai/whisper-tiny: encoder.layers.0",
    build=lambda batch: models.huggingface("openai/whisper-tiny", "encoder.layers.0"),
    call=lambda layer, hidden_states: layer(hidden_states, attention_mask=None),
    inputs=lambda batch: {"hidden_states": (batch, 1500, 384)},
    cases={"b1": {"batch": 1}, "b8": {"batch": 8}},
    stages=[
        ("attn_norm", "self_attn_layer_norm"),
        ("attention", "self_attn"),
        ("mlp_norm", "final_layer_norm"),
        ("fc1+gelu", "fc1"),
        ("fc2+residual", "fc2"),
    ],
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1},
    why="Long sequences (1500 frames) with a narrow model (384): activations are large relative "
    "to the weights, so intermediate traffic dominates.",
)
