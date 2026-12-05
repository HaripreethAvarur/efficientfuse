"""ViT-Base/16: one encoder layer at 224x224 (196 patches + CLS token)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="ViT layer: LayerNorm -> attention -> +res -> LayerNorm -> GELU MLP -> +res",
    source="google/vit-base-patch16-224: layers.0",
    build=lambda batch: models.huggingface("google/vit-base-patch16-224", "layers.0"),
    inputs=lambda batch: {"hidden_states": (batch, 197, 768)},
    cases={"b1": {"batch": 1}, "b64": {"batch": 64}},
    stages=[
        ("attn+norm", "layernorm_before"),
        ("fc1", "mlp.fc1"),
        ("act", "mlp.activation_fn"),
        ("fc2", "mlp.fc2"),
        ("residual", "@add"),
    ],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    case_overrides={
        "b1": {
            "gemm_backend": "fuse_epilogue",
            "relax_triton": True,
            "stages": [
                ("attn+norm", "layernorm_before"),
                ("fc1", "mlp.fc1"),
                ("act", "mlp.activation_fn"),
                ("fc2", "mlp.fc2"),
                ("residual", "@add"),
            ],
        },
    },
    check_case={"batch": 1},
    why="The standard vision transformer block; 197-token rows keep attention small and the "
    "LayerNorm/residual traffic relatively large.",
)
