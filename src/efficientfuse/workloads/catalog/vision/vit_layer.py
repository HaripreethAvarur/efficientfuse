"""ViT-Base/16: one encoder layer at 224x224 (196 patches + CLS token)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="ViT layer: LayerNorm -> attention -> +res -> LayerNorm -> GELU MLP -> +res",
    source="google/vit-base-patch16-224: layers.0",
    build=lambda batch: models.huggingface("google/vit-base-patch16-224", "layers.0"),
    inputs=lambda batch: {"hidden_states": (batch, 197, 768)},
    cases={"b8": {"batch": 8}, "b64": {"batch": 64}},
    stages=[
        ("ln_before", "layernorm_before"),
        ("attention", "attention"),
        ("ln_after", "layernorm_after"),
        ("mlp", "mlp"),
    ],
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1},
    why="The standard vision transformer block; 197-token rows keep attention small and the "
    "LayerNorm/residual traffic relatively large.",
)
