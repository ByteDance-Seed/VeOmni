"""MiniMax-H3 Qwen3-VL text encoder SeedOmni module (shared by AV and Image variants).

Standalone single-file implementation of ``MiniMaxH3TextEncoder`` and its
SeedOmni module wrapper ``MiniMaxH3TextEncoderModule``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from transformers import Qwen3VLConfig, Qwen3VLModel

from veomni.models.configuration_base import as_veomni_config

from ....mixins.base_mixin import BaseMixin
from ....mixins.offline_encoding_mixin import OfflineEncodingMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from ..item_meta import NEG_TEXT_TOKEN_TAGS_KEY, TEXT_ENCODED_KEY, TEXT_TOKEN_TAGS_KEY
from .configuration import MiniMaxH3TextEncoderConfig
from .processing import MiniMaxH3TextEncoderPreprocessor


class MiniMaxH3TextEncoder(torch.nn.Module):
    """Truncated Qwen3-VL text+vision encoder matching the released MiniMax-H3 checkpoint."""

    def __init__(self, num_retained_layers: int = 64, config: Any = None) -> None:
        super().__init__()
        self.num_retained_layers = num_retained_layers
        qwen_config = Qwen3VLConfig(
            **{
                "architectures": ["Qwen3VLForConditionalGeneration"],
                "image_token_id": 151655,
                "model_type": "qwen3_vl",
                "text_config": {
                    "attention_bias": False,
                    "attention_dropout": 0.0,
                    "bos_token_id": 151643,
                    "dtype": "bfloat16",
                    "eos_token_id": 151645,
                    "head_dim": 128,
                    "hidden_act": "silu",
                    "hidden_size": 5120,
                    "initializer_range": 0.02,
                    "intermediate_size": 25600,
                    "max_position_embeddings": 262144,
                    "model_type": "qwen3_vl_text",
                    "num_attention_heads": 64,
                    "num_hidden_layers": num_retained_layers,
                    "num_key_value_heads": 8,
                    "rms_norm_eps": 1e-06,
                    "rope_scaling": {
                        "mrope_interleaved": True,
                        "mrope_section": [24, 20, 20],
                        "rope_type": "default",
                    },
                    "rope_theta": 5000000,
                    "use_cache": True,
                    "vocab_size": 151936,
                },
                "tie_word_embeddings": False,
                "transformers_version": "4.57.0.dev0",
                "video_token_id": 151656,
                "vision_config": {
                    "deepstack_visual_indexes": [8, 16, 24],
                    "depth": 27,
                    "hidden_act": "gelu_pytorch_tanh",
                    "hidden_size": 1152,
                    "in_channels": 3,
                    "initializer_range": 0.02,
                    "intermediate_size": 4304,
                    "model_type": "qwen3_vl",
                    "num_heads": 16,
                    "num_position_embeddings": 2304,
                    "out_hidden_size": 5120,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                },
                "vision_end_token_id": 151653,
                "vision_start_token_id": 151652,
            }
        )
        qwen_config = as_veomni_config(qwen_config, validate=False)
        if config is not None and getattr(config, "ops_implementation", None):
            qwen_config._set_ops_implementation(config.ops_implementation)
        self.model = Qwen3VLModel(qwen_config)
        self.model.language_model.norm = torch.nn.Identity()
        self.config = qwen_config
        self.image_token_id = qwen_config.image_token_id
        self.video_token_id = qwen_config.video_token_id

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        mm_token_type_ids = None
        if pixel_values is not None or pixel_values_videos is not None:
            mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
            mm_token_type_ids[input_ids == self.image_token_id] = 1
            mm_token_type_ids[input_ids == self.video_token_id] = 2
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            output_hidden_states=False,
            use_cache=False,
            return_dict=True,
            **kwargs,
        )
        return outputs.last_hidden_state[0]


def _conversation_samples(conversation_list: list[Any]) -> list[list[ConversationItem]]:
    if not conversation_list:
        return []
    if isinstance(conversation_list[0], ConversationItem):
        return [list(conversation_list)]
    return conversation_list


def _build_qwen_text_encoder(config: MiniMaxH3TextEncoderConfig) -> torch.nn.Module:
    if config.qwen_config is None:
        return MiniMaxH3TextEncoder(num_retained_layers=config.num_retained_layers, config=config)

    # Custom/tiny Qwen3VLConfig path for lightweight tests while keeping identical weight layout.
    encoder = torch.nn.Module()
    qwen_cfg = Qwen3VLConfig(**config.qwen_config)
    qwen_cfg.text_config.num_hidden_layers = config.num_retained_layers
    qwen_cfg = as_veomni_config(qwen_cfg)
    if getattr(config, "ops_config", None) is not None and config.ops_config.attn_implementation:
        qwen_cfg._attn_implementation = config.ops_config.attn_implementation
    encoder.num_retained_layers = config.num_retained_layers
    encoder.model = Qwen3VLModel(qwen_cfg)
    encoder.model.language_model.norm = torch.nn.Identity()

    def _forward(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = encoder.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            output_hidden_states=False,
            use_cache=False,
        )
        return out.last_hidden_state[0]

    encoder.forward = _forward
    return encoder


class TrainingMixin(TrainingModuleMixin):
    config: MiniMaxH3TextEncoderConfig
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._text_items: list[ConversationItem] = []

    @pre_forward("encode", "offline_encode")
    def encode_pre(
        self, conversation_list: Optional[list[list[ConversationItem]]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        items = [
            item
            for item in iter_desired_items(conversation_list or [], types=["text"])
            if not item.meta.get(TEXT_ENCODED_KEY)
        ]
        self._text_items = items
        payloads = [item.value for item in items]
        return {"payloads": payloads}

    @post_forward("encode", "offline_encode")
    def encode_post(self, encoded: list[dict[str, torch.Tensor]]) -> Dict[str, Any]:
        for item, result in zip(self._text_items, encoded):
            prompt_embeds = result["prompt_embeds"]
            if "unconditional_prompt_embeds" in result:
                item.value = {
                    "prompt_embeds": prompt_embeds,
                    "unconditional_prompt_embeds": result["unconditional_prompt_embeds"],
                }
            else:
                item.value = prompt_embeds
            if "text_token_tags" in result:
                item.meta[TEXT_TOKEN_TAGS_KEY] = result["text_token_tags"]
            if "unconditional_text_token_tags" in result:
                item.meta[NEG_TEXT_TOKEN_TAGS_KEY] = result["unconditional_text_token_tags"]
            item.meta[TEXT_ENCODED_KEY] = True
        conversation = self._conversation_carrier
        self._conversation_carrier, self._text_items = None, []
        return {"conversation_list": conversation}

    @pre_forward("online_process")
    def online_process_pre(
        self, conversation_list: Optional[list[list[ConversationItem]]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del kwargs
        raw = sum(
            1
            for item in iter_desired_items(conversation_list or [], types=["text"])
            if not item.meta.get(TEXT_ENCODED_KEY)
        )
        if raw:
            raise ValueError(
                f"minimax_h3_text_encoder.online_process got {raw} unencoded text item(s). "
                "Run `train.training_task: offline_embedding` first and train with `data.data_type: seedomni_cached`."
            )
        return {}


class MiniMaxH3TextEncoderModule(TrainingMixin, BaseMixin, OfflineEncodingMixin, PretrainedOmniModule):
    """Frozen, cacheable Qwen3-VL text encoder for MiniMax-H3 AV and Image models."""

    config_class = MiniMaxH3TextEncoderConfig
    preprocessor_class = MiniMaxH3TextEncoderPreprocessor
    # Shard only the always-executed language decoder layers; vision blocks are
    # skipped when a sample has no visual inputs, which would skew FSDP2 ranks.
    _no_split_modules = ["Qwen3VLTextDecoderLayer"]
    _supports_sdpa = True
    _supports_flash_attn = True
    main_input_name = "payloads"

    def __init__(self, config: MiniMaxH3TextEncoderConfig) -> None:
        super().__init__(config)
        self.text_encoder = _build_qwen_text_encoder(config)
        self._processor: Any = None
        self._tokenizer: Any = None
        self.post_init()

    @property
    def processor(self) -> Any:
        return self._processor

    @processor.setter
    def processor(self, value: Any) -> None:
        self._processor = value
        if value is not None and getattr(value, "tokenizer", None) is not None:
            self._tokenizer = value.tokenizer

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, value: Any) -> None:
        self._tokenizer = value

    def freeze_model(self) -> None:
        if self.config.freeze:
            self.requires_grad_(False)

    def _encode_single_payload(self, payload: dict[str, Any]) -> torch.Tensor:
        device = next(self.text_encoder.parameters()).device
        dtype = next(self.text_encoder.parameters()).dtype
        input_ids = payload["input_ids"]
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(device=device, dtype=torch.long, non_blocking=True)
        attn_mask = payload.get("attention_mask")
        if attn_mask is None:
            attn_mask = torch.ones_like(input_ids)
        else:
            if attn_mask.ndim == 1:
                attn_mask = attn_mask.unsqueeze(0)
            attn_mask = attn_mask.to(device=device, dtype=torch.long, non_blocking=True)
        call_kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attn_mask}
        if payload.get("pixel_values") is not None:
            call_kwargs["pixel_values"] = payload["pixel_values"].to(device=device, dtype=dtype, non_blocking=True)
            call_kwargs["image_grid_thw"] = payload["image_grid_thw"].to(
                device=device, dtype=torch.long, non_blocking=True
            )
        if payload.get("pixel_values_videos") is not None:
            call_kwargs["pixel_values_videos"] = payload["pixel_values_videos"].to(
                device=device, dtype=dtype, non_blocking=True
            )
            call_kwargs["video_grid_thw"] = payload["video_grid_thw"].to(
                device=device, dtype=torch.long, non_blocking=True
            )
        return self.text_encoder(**call_kwargs)

    @torch.no_grad()
    def forward(self, payloads: list[dict[str, Any]], **kwargs: Any) -> Dict[str, list[dict[str, torch.Tensor]]]:
        del kwargs
        outputs: list[dict[str, torch.Tensor]] = []
        for payload in payloads:
            item_out: dict[str, torch.Tensor] = {
                "prompt_embeds": self._encode_single_payload(payload),
            }
            if "text_token_tags" in payload:
                item_out["text_token_tags"] = payload["text_token_tags"].detach().cpu().long()
            if "negative" in payload:
                neg = payload["negative"]
                item_out["unconditional_prompt_embeds"] = self._encode_single_payload(neg)
                if "text_token_tags" in neg:
                    item_out["unconditional_text_token_tags"] = neg["text_token_tags"].detach().cpu().long()
            outputs.append(item_out)
        return {"encoded": outputs}

    def encode(self, payloads: list[dict[str, Any]], **kwargs: Any) -> Dict[str, list[dict[str, torch.Tensor]]]:
        return self.forward(payloads=payloads, **kwargs)

    def offline_encode(
        self, payloads: list[dict[str, Any]], **kwargs: Any
    ) -> Dict[str, list[dict[str, torch.Tensor]]]:
        return self.forward(payloads=payloads, **kwargs)

    def online_process(self, **kwargs: Any) -> Dict[str, Any]:
        del kwargs
        return {}

    @torch.no_grad()
    def encode_prompt(
        self,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """FSM endpoint: encode positive (and optional negative) prompt via ``self.forward``."""
        del kwargs
        if not conversation_list:
            raise ValueError("minimax_h3_text_encoder.encode_prompt requires a non-empty conversation_list.")
        samples = _conversation_samples(conversation_list)
        if len(samples) != 1:
            raise ValueError(f"MiniMax-H3 inference encodes one sample at a time, got {len(samples)}.")
        sample = samples[0]
        text_items = [item for item in sample if item.type == "text" and not item.is_dummy]
        if len(text_items) != 1:
            raise ValueError(f"MiniMax-H3 inference expects one text prompt item, got {len(text_items)}.")
        text_item = text_items[0]
        gen_kwargs = generation_kwargs or {}
        cfg_scale = float(gen_kwargs.get("cfg_scale", 1.0))
        need_negative = cfg_scale != 1.0 and self.config.task_mode not in ("t2i", "i2i")

        if isinstance(text_item.value, str):
            pre = MiniMaxH3TextEncoderPreprocessor(self.config, processor=self._processor, tokenizer=self._tokenizer)
            neg_prompt = str(gen_kwargs.get("negative_prompt", self.config.negative_prompt)) if need_negative else None
            payload = pre.preprocess_prompt_item(sample, text_item, inference=True, negative_prompt=neg_prompt)
        elif isinstance(text_item.value, dict) and "input_ids" in text_item.value:
            payload = dict(text_item.value)
            if need_negative and "negative" not in payload:
                pre = MiniMaxH3TextEncoderPreprocessor(
                    self.config, processor=self._processor, tokenizer=self._tokenizer
                )
                neg_prompt = str(gen_kwargs.get("negative_prompt", self.config.negative_prompt))
                neg_item = ConversationItem(type="text", value=neg_prompt, role="user")
                neg_sample = [] if self.config.drop_visual_in_negative else sample
                payload["negative"] = pre.preprocess_prompt_item(neg_sample, neg_item, inference=True)
        else:
            raise TypeError(
                f"Expected string or preprocessed prompt payload on text item, got {type(text_item.value).__name__}."
            )

        encoded = self.forward(payloads=[payload])["encoded"][0]
        text_item.value = encoded["prompt_embeds"]
        if "text_token_tags" in encoded:
            text_item.meta[TEXT_TOKEN_TAGS_KEY] = encoded["text_token_tags"]
        text_item.meta[TEXT_ENCODED_KEY] = True

        out: dict[str, Any] = {
            "conversation_list": conversation_list,
            "prompt_embeds": encoded["prompt_embeds"],
            "text_token_tags": text_item.meta.get(TEXT_TOKEN_TAGS_KEY),
        }
        if "unconditional_prompt_embeds" in encoded:
            out["negative_prompt_embeds"] = encoded["unconditional_prompt_embeds"]
            out["negative_text_token_tags"] = encoded.get("unconditional_text_token_tags")
        return out
