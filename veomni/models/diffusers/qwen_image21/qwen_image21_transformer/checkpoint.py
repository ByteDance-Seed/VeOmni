"""Diffusers 0.37 checkpoint I/O for the native DiT."""

import json

from diffusers import ConfigMixin, ModelMixin
from diffusers.utils import SAFETENSORS_WEIGHTS_NAME, WEIGHTS_NAME, _add_variant
from transformers.modeling_utils import get_state_dict_dtype, load_state_dict
from transformers.utils import cached_file

from .configuration_qwen_image21_transformer import QWEN_IMAGE21_MODEL_FIELDS, QwenImage21Transformer2DConfig


def resolve_diffusers_dtype(path, variant, use_safetensors, hub_kwargs):
    """Read tensor metadata before Diffusers 0.37 creates an FP32 model."""
    names = [SAFETENSORS_WEIGHTS_NAME] if use_safetensors is not False else []
    if use_safetensors is not True:
        names.append(WEIGHTS_NAME)
    for name in names:
        indexes = [_add_variant(f"{name}.index.json", variant)]
        if variant:
            indexes.append(f"{name}.{variant}.index.json")  # Older Diffusers shard index.
        for filename in [*indexes, _add_variant(name, variant)]:
            file = cached_file(
                path,
                filename,
                _raise_exceptions_for_missing_entries=False,
                _raise_exceptions_for_connection_errors=False,
                **hub_kwargs,
            )
            if file is None:
                continue
            if filename.endswith(".json"):
                with open(file, encoding="utf-8") as stream:
                    shard = next(iter(json.load(stream)["weight_map"].values()))
                file = cached_file(path, shard, **hub_kwargs)
            return get_state_dict_dtype(load_state_dict(file, map_location="meta"))
    raise OSError(f"Cannot find Qwen-Image 2.1 Diffusers weights for variant {variant!r} in {path}.")


class QwenImage21Transformer2DModel(ModelMixin, ConfigMixin):
    """Expose the native module names to the Diffusers serializer and resolver."""

    def __init__(self, model):
        super().__init__()
        for name, module in model.named_children():
            self.add_module(name, module)
        self.register_to_config(
            **model.config.to_diffuser_dict(), ops_implementation=dict(model.config.ops_implementation)
        )

    @classmethod
    def from_config(cls, config, **overrides):
        from .modeling_qwen_image21_transformer import QwenImage21Transformer2DModel as NativeTransformer

        fields = {
            k: v
            for k, v in {**config, **overrides}.items()
            if k in QWEN_IMAGE21_MODEL_FIELDS or k == "ops_implementation"
        }
        return cls(NativeTransformer(QwenImage21Transformer2DConfig(**fields)))
