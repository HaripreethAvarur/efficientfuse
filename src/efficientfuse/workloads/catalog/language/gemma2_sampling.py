"""Gemma 2: final-logit soft-capping and the sampling softmax over the 256,000-token vocabulary."""

import torch

from efficientfuse.workloads.registry import Workload

CAP = 30.0  # google/gemma-2-2b config: final_logit_softcapping
TEMPERATURE = 0.7  # a common sampling temperature


def gemma2_sampling(logits):
    capped = torch.tanh(logits / CAP) * CAP
    return torch.softmax(capped.float() / TEMPERATURE, -1)


WORKLOAD = Workload(
    formula="softmax(tanh(logits / 30) * 30 / 0.7) over 256,000 tokens",
    source="google/gemma-2-2b: final_logit_softcapping (Gemma2ForCausalLM) + sampling softmax",
    build=lambda batch: gemma2_sampling,
    inputs=lambda batch: {"logits": (batch, 256000)},
    cases={"b1": {"batch": 1}, "b8": {"batch": 8}, "b32": {"batch": 32}, "b128": {"batch": 128}},
    stages=[("softcap", "@div"), ("temperature", "@_to_copy"), ("softmax", "@softmax")],
    gemm_backend="fuse_epilogue",
    dtype="bfloat16",
    rtol=2e-2,
    atol=2e-2,
    check_case={"batch": 2},
    why="Rows of 256,000 do not fit on chip, so the fused kernel walks each row several times and "
    "recomputes the soft-cap in every pass; a split stores the capped logits once.",
)
