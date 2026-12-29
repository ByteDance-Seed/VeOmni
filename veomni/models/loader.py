# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Construct a model class, then optionally load weights."""

from abc import ABC, abstractmethod

import torch
from transformers import PreTrainedModel


try:
    from transformers.initialization import no_init_weights
except ImportError:
    from transformers.modeling_utils import no_init_weights

from veomni.models.checkpoint.weights import init_empty_weights, load_model_weights, tie_word_embeddings_if_requested
from veomni.models.configuration_base import as_hf_config
from veomni.models.registry import get_model_class
from veomni.plugins import load_plugins, resolve_modeling_loader
from veomni.utils import logging
from veomni.utils.env import get_env


logger = logging.get_logger(__name__)


class BaseModelLoader(ABC):
    """Construct a model class, then optionally load weights."""

    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def load_model(self, model_config, **kwargs):
        """Return an initialized model, optionally filled from ``weights_path``."""
        raise NotImplementedError


class HuggingfaceLoader(BaseModelLoader):
    """Build an upstream HuggingFace class via ``from_config``."""

    def __init__(self, model_cls: PreTrainedModel):
        super().__init__()
        self.model_cls = model_cls

    def load_model(self, init_kwargs: dict, **kwargs):
        """Construct ``model_cls`` and optionally load checkpoint weights."""
        init_kwargs = {**init_kwargs, "config": as_hf_config(init_kwargs["config"])}
        init_kwargs.pop("trust_remote_code", True)

        init_device = kwargs.pop("init_device", "cuda")
        weights_path = kwargs.pop("weights_path", None)
        empty_init = kwargs.pop("empty_init", False)

        logger.info_rank0(
            f"Loading model from Huggingface modeling.\n"
            f"init_device: {init_device}\n"
            f"empty_init: {empty_init}\n"
            f"weights_path: {weights_path}"
        )

        if weights_path is None:
            if init_device == "meta":
                with init_empty_weights():
                    logger.info_rank0("Init empty model on meta device from config without init_weights.")
                    model = self.model_cls.from_config(**init_kwargs)
            else:
                with torch.device(init_device):
                    logger.info_rank0("Init empty model from config.")
                    model = self.model_cls.from_config(**init_kwargs)
        else:
            with init_empty_weights():
                model = self.model_cls.from_config(**init_kwargs)
            if not empty_init:
                load_model_weights(model, weights_path, init_device)

        return model


class CustomizedModelingLoader(BaseModelLoader):
    """Build a registered models class via ``_from_config``."""

    def __init__(self, model_cls: PreTrainedModel):
        super().__init__()
        self.model_cls = model_cls

    def load_model(self, init_kwargs: dict, **kwargs):
        """Construct ``model_cls`` and optionally load checkpoint weights."""
        init_kwargs.pop("trust_remote_code", True)

        init_device = kwargs.pop("init_device", "cuda")
        weights_path = kwargs.pop("weights_path", None)
        empty_init = kwargs.pop("empty_init", False)

        logger.info_rank0(
            f"Loading model from customized modeling.\n"
            f"init_device: {init_device}\n"
            f"empty_init: {empty_init}\n"
            f"weights_path: {weights_path}"
        )

        if weights_path is None:
            if init_device == "meta":
                with init_empty_weights():
                    logger.info_rank0("Init empty model on meta device from config without init_weights.")
                    model = self.model_cls._from_config(**init_kwargs)
            else:
                with torch.device(init_device):
                    logger.info_rank0("Init empty model from config.")
                    model = self.model_cls._from_config(**init_kwargs)
        else:
            with init_empty_weights(), no_init_weights():
                model = self.model_cls._from_config(**init_kwargs)

            if not empty_init:
                load_model_weights(model, weights_path, init_device)
            else:
                # ``load_model_weights`` re-ties at the end of its own
                # ``post_process_after_weight_loading``, so when weights were read
                # the tie has already happened. ``empty_init`` skips that call — the
                # model was built under ``init_empty_weights()``, which leaves a tied
                # pair as two separate storages — so the tie is owed here instead.
                try:
                    tie_word_embeddings_if_requested(model)
                except Exception as e:
                    logger.info_rank0(f"Failed to tie embeddings: {e}")

        return model


def get_loader(model_config, modeling_backend: str | None = None):
    """Return a HuggingFace, plugin, or customized loader for ``model_config``."""
    resolved_backend = modeling_backend if modeling_backend is not None else get_env("MODELING_BACKEND")
    if resolved_backend == "hf":
        model_cls = get_model_class(model_config, modeling_backend=resolved_backend)
        return HuggingfaceLoader(model_cls=model_cls)
    load_plugins()
    custom_loader = resolve_modeling_loader(model_config)
    if custom_loader is not None:
        return custom_loader
    model_cls = get_model_class(model_config, modeling_backend=resolved_backend)
    return CustomizedModelingLoader(model_cls=model_cls)
