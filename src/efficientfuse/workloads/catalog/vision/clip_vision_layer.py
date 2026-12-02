"""CLIP ViT-B/32 image encoder: one encoder layer (50 tokens) with QuickGELU."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

MODEL = "openai/clip-vit-base-patch32"

WORKLOAD = Workload(
    formula="CLIP layer: LayerNorm -> attention -> +res -> LayerNorm -> QuickGELU MLP -> +res",
    source=f"{MODEL}: vision encoder.layers.0",
    build=lambda batch: models.huggingface(MODEL, "encoder.layers.0", auto_class="CLIPVisionModel"),
    call=lambda layer, hidden_states: layer(hidden_states, attention_mask=None),
    inputs=lambda batch: {"hidden_states": (batch, 50, 768)},
    cases={"b4": {"batch": 4}, "b256": {"batch": 256}},
    stages=[
        ("attn+norm", "layer_norm1"),
        ("fc1", "mlp.fc1"),
        ("act", "mlp.activation_fn"),
        ("fc2", "mlp.fc2"),
        ("residual", "@add"),
    ],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1},
    why="Short sequences and large batches (image retrieval) make this layer memory-bound.",
)
