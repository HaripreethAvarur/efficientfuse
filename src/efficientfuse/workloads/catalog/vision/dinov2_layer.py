"""DINOv2-small: one encoder layer with LayerScale (257 tokens at 224x224)."""

from efficientfuse.workloads import models
from efficientfuse.workloads.registry import Workload

WORKLOAD = Workload(
    formula="DINOv2 layer: LN -> attention -> LayerScale -> +res -> LN -> MLP -> LayerScale -> +res",
    source="facebook/dinov2-small: encoder.layer.0",
    build=lambda batch: models.huggingface("facebook/dinov2-small", "encoder.layer.0"),
    inputs=lambda batch: {"hidden_states": (batch, 257, 384)},
    cases={"b1": {"batch": 1}, "b64": {"batch": 64}},
    stages=[
        ("attn+norm", "norm1"),
        ("fc1", "mlp.fc1"),
        ("act", "mlp.activation_fn"),
        ("fc2", "mlp.fc2"),
        ("residual", "layer_scale2"),
    ],
    dtype="bfloat16",
    gemm_backend="fuse_epilogue",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 1},
    why="LayerScale adds a per-channel multiply before each residual add, a cheap epilogue "
    "that can ride on either side of a cut.",
)
