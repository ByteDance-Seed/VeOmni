# Writing a VeOmni Plugin (Custom Models & Custom Ops)

VeOmni discovers external extensions via Python's standard `importlib.metadata` entry-point group `veomni.plugins`. This lets downstream packages (internal model stacks, hardware kernels, or RL adapters) register custom models and custom ops automatically in every process and Ray worker without hardcoding private imports or monkey-patching `veomni` internals.

## Package Layout

```text
my-veomni-plugin/
├── pyproject.toml
└── my_veomni_plugin/
    └── __init__.py
```

### 1. Declare the Entry Point (`pyproject.toml`)

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "my-veomni-plugin"
version = "0.1.0"
dependencies = ["veomni"]

[project.entry-points."veomni.plugins"]
my_plugin = "my_veomni_plugin:register_plugin"
```

### 2. Register a Custom Model & a Custom Op (`my_veomni_plugin/__init__.py`)

```python
from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from veomni.models.configuration_base import get_veomni_config_class
from veomni.models.loader import BaseModelLoader
from veomni.ops import register_op
from veomni.plugins import register_modeling_resolver


class MyCustomConfig(PretrainedConfig):
    model_type = "my_custom_lm"

    def __init__(self, hidden_size: int = 1024, vocab_size: int = 32000, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size


class MyCustomModel(nn.Module):
    def __init__(self, config: MyCustomConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, **kwargs):
        return self.lm_head(self.embed(input_ids))


class MyCustomModelLoader(BaseModelLoader):
    def __init__(self, model_config: Any):
        super().__init__()
        self.model_config = model_config

    def load_model(self, init_kwargs: dict, **kwargs) -> nn.Module:
        return MyCustomModel(init_kwargs["config"])


def _load_custom_config(config_path: str, **kwargs):
    # Return None to let VeOmni's default HF/built-in resolution handle other paths.
    if not os.path.exists(os.path.join(config_path, "my_custom_marker.json")):
        return None
    # Wrap with get_veomni_config_class so config.ops_config is available to build_foundation_model.
    veomni_cfg_cls = get_veomni_config_class(MyCustomConfig)
    return veomni_cfg_cls.from_pretrained(config_path, **kwargs)


def _my_custom_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, variance_epsilon: float):
    variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
    return (hidden_states * torch.rsqrt(variance + variance_epsilon)).to(weight.dtype) * weight


def register_plugin() -> None:
    """Called once by veomni.plugins.load_plugins() in deterministic entry-point order."""
    # 1. Custom model: declarative resolver (honors modeling_backend="hf" precedence).
    register_modeling_resolver(
        name="my_custom_lm",
        can_handle=lambda cfg: getattr(cfg, "model_type", None) == "my_custom_lm",
        build_config=_load_custom_config,
        build_loader=MyCustomModelLoader,
        priority=10,
    )

    # 2. Custom op: register directly into VeOmni's OP_REGISTRY.
    register_op(
        op="rms_norm",
        variant="standard",
        impl="my_custom_rmsnorm",
        fn=_my_custom_rms_norm,
    )
```

## Install & Verify

```bash
pip install -e ./my-veomni-plugin

# 1. Verify entry-point discovery
python -c "from veomni.plugins import load_plugins; print(load_plugins())"
# ['my_plugin']

# 2. Disable all plugins for pure-OSS runs or debugging
VEOMNI_DISABLE_PLUGINS=1 python -c "from veomni.plugins import load_plugins; print(load_plugins())"
# []

# 3. Force upstream HuggingFace modeling even when a modeling plugin is installed
python train.py config.yaml --model.modeling_backend=hf ...
```

## Notes

- **Ordering & collisions**: Entry points are loaded in deterministic alphabetical order, modeling resolvers are dispatched by `(-priority, name)`, and duplicate resolver names raise `ValueError`.
- **Fail-fast loading**: Exceptions raised during `register_plugin()` propagate as `RuntimeError` so distributed ranks never silently diverge.
- **Custom ops**: Always register kernels via `veomni.ops.register_op(...)` inside `register_plugin()` rather than monkey-patching `veomni.ops.kernels.*`.
