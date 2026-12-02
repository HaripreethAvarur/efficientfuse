"""Load real layers with their pretrained weights from Hugging Face, torchvision, and diffusers.

Each loader downloads the model once (into the usual Hugging Face / torch hub caches), keeps it in
memory for the process, and returns a deep copy of the requested submodule, so the caller can
move and cast it freely.
"""

from collections import OrderedDict
import copy
from functools import lru_cache


@lru_cache(maxsize=None)
def _transformers_model(model_id, auto_class):
    import torch
    import transformers

    loader = getattr(transformers, auto_class)
    return loader.from_pretrained(model_id, dtype=torch.float32).eval()


@lru_cache(maxsize=None)
def _torchvision_model(name):
    import torchvision

    return getattr(torchvision.models, name)(weights="DEFAULT").eval()


@lru_cache(maxsize=None)
def _diffusers_model(class_name, model_id, subfolder):
    import torch
    import diffusers

    loader = getattr(diffusers, class_name)
    kwargs = {"subfolder": subfolder} if subfolder else {}
    return loader.from_pretrained(model_id, torch_dtype=torch.float32, **kwargs).eval()


def _part(model, path):
    return copy.deepcopy(model.get_submodule(path) if path else model)


def huggingface(model_id, path="", *, auto_class="AutoModel"):
    """A submodule of a transformers model, e.g. huggingface("google-bert/bert-base-uncased",
    "encoder.layer.0")."""
    return _part(_transformers_model(model_id, auto_class), path)


def huggingface_with_rope(model_id, path, *, batch, seq, auto_class="AutoModelForCausalLM"):
    """A decoder submodule plus the model's real rotary embeddings for `seq` positions.

    The cos/sin tables are attached as buffers `rope_cos` / `rope_sin`, so they move to the GPU
    and change dtype together with the layer. Pass them as `position_embeddings` in `call`.
    """
    import torch

    model = _transformers_model(model_id, auto_class)
    part = _part(model, path)
    positions = torch.arange(seq).unsqueeze(0).expand(batch, -1)
    probe = torch.zeros(batch, seq, model.config.hidden_size)
    with torch.no_grad():
        cos, sin = model.model.rotary_emb(probe, positions)
    part.register_buffer("rope_cos", cos.contiguous())
    part.register_buffer("rope_sin", sin.contiguous())
    return part


def torchvision(name, path=""):
    """A submodule of a torchvision model with its default ImageNet weights."""
    return _part(_torchvision_model(name), path)


def diffusers(class_name, model_id, path="", *, subfolder=None):
    """A submodule of a diffusers model, e.g. diffusers("UNet2DModel", "google/ddpm-cifar10-32")."""
    return _part(_diffusers_model(class_name, model_id, subfolder), path)


def sequence(**modules):
    """Run several modules one after another, keeping their names as stage names."""
    import torch

    class Sequence(torch.nn.Sequential):
        def forward(self, hidden_states):
            for module in self:
                hidden_states = module(hidden_states)
            return hidden_states

    return Sequence(OrderedDict(modules))


def mlp_half(model_id, layer_path, *, auto_class="AutoModelForCausalLM"):
    """The second half of a pre-norm decoder layer: h + mlp(post_attention_layernorm(h))."""
    import torch

    layer = _transformers_model(model_id, auto_class).get_submodule(layer_path)

    class MlpHalf(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = copy.deepcopy(layer.post_attention_layernorm)
            self.mlp = copy.deepcopy(layer.mlp)

        def forward(self, hidden_states):
            return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))

    return MlpHalf()
