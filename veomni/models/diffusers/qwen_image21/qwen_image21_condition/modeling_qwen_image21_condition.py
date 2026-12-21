from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from veomni.data.multimodal.dit.qwen_image21 import (
    resize_qwen_image21_reference_image,
    resize_qwen_image21_training_image,
)
from veomni.distributed.parallel_state import get_parallel_state
from veomni.models.modeling_base import VeOmniPreTrainedModel
from veomni.utils.device import get_device_type

from ..layout import TOKENS_PER_SLOT, prompt_segments
from .cache_metadata import condition_fingerprint
from .configuration_qwen_image21_condition import QwenImage21ConditionModelConfig
from .vae_encoder import QwenImage21VAEEncoder


_TRAINING_TIME_SCALE = 1000
QWEN_IMAGE21_CONDITION_VERSION = 3
_MAX_TEXT_POSITIONS = 8192
_SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
_PROMPT_TAIL = "<|im_end|>\n<|im_start|>assistant\n"
_PROMPT_TEMPLATE = (
    f"<|im_start|>system\n{_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{{references}}{{prompt}}{_PROMPT_TAIL}"
)


def _build_training_schedule(steps):
    """Build the DiffSynth Qwen-Image Flow Matching grid in FP32."""
    sigmas = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32, device="cpu")[:-1]
    shift = math.exp(0.8)
    sigmas = shift / (shift + (1 / sigmas - 1))
    one_minus_sigma = 1 - sigmas
    sigmas = 1 - one_minus_sigma / (one_minus_sigma[-1] / (1 - 0.02))
    timesteps = sigmas * _TRAINING_TIME_SCALE
    curve = torch.exp(-2 * ((timesteps - _TRAINING_TIME_SCALE / 2) / _TRAINING_TIME_SCALE) ** 2)
    curve = curve - curve.min()
    weights = curve * (_TRAINING_TIME_SCALE / curve.sum())
    if steps != _TRAINING_TIME_SCALE:
        weights = weights * (steps / _TRAINING_TIME_SCALE)
        weights = weights + weights[1]
    return sigmas, timesteps, weights


class QwenImage21ConditionModel(VeOmniPreTrainedModel):
    """Frozen Qwen3-VL/RGBA VAE encoding and flow-matching input construction."""

    config_class = QwenImage21ConditionModelConfig
    supports_gradient_checkpointing = False

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        return attn_implementation

    def __init__(self, config: QwenImage21ConditionModelConfig, meta_init=False, **kwargs):
        super().__init__(config, **kwargs)
        self.processor = None
        self.text_encoder = None
        self.vae = None
        parallel = get_parallel_state()
        self._sp_size = parallel.sp_size
        seed = (config.seed or 0) + parallel.dp_rank
        self.generator = torch.Generator(device=get_device_type()).manual_seed(seed)
        self.timestep_generator = torch.Generator(device="cpu").manual_seed(seed)
        base = config.base_model_path
        self._sigmas, self._timesteps, self._loss_weights = _build_training_schedule(config.num_train_timesteps)
        hub = dict(getattr(config, "_component_hub_kwargs", {}))
        self.vae_config, revision = QwenImage21VAEEncoder.load_config(
            base, subfolder=config.vae_subfolder, return_commit_hash=True, **hub
        )
        if self.vae_config.get("scale_factor_spatial", 16) != 16 or self.vae_config["z_dim"] != 64:
            raise ValueError("Qwen-Image 2.1 requires a 64-channel VAE with spatial compression factor 16.")
        self.condition_fingerprint = condition_fingerprint(config, self.vae_config, revision, metadata_only=meta_init)
        self._latent_stats = {}
        if meta_init:
            return
        if revision:
            hub["revision"] = revision
        self.processor = Qwen3VLProcessor.from_pretrained(base, subfolder=config.processor_subfolder, **hub)
        self.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            base,
            subfolder=config.text_encoder_subfolder,
            **hub,
            dtype=getattr(torch, config.text_encoder_dtype),
            attn_implementation=config.text_encoder_attn_implementation,
        ).eval()
        self.vae, loading_info = QwenImage21VAEEncoder.from_pretrained(
            base,
            subfolder=config.vae_subfolder,
            **hub,
            torch_dtype=getattr(torch, config.vae_dtype),
            output_loading_info=True,
        )
        if any(loading_info.values()):
            raise ValueError(f"Incompatible Qwen-Image 2.1 VAE encoder checkpoint: {loading_info}")
        self.vae.eval()
        self.requires_grad_(False)
        system_message = [{"role": "system", "content": [{"type": "text", "text": _SYSTEM_PROMPT}]}]
        system_tokens = self.processor.apply_chat_template(system_message, tokenize=True, return_dict=False)
        self._system_tokens = len(
            system_tokens if not system_tokens or isinstance(system_tokens[0], int) else system_tokens[0]
        )
        self._image_token_id = self.processor.tokenizer.encode("<|image_pad|>")[0]

    @staticmethod
    def _as_list(value, length=None):
        if value is None:
            return [None] * length if length is not None else []
        return value if isinstance(value, list) else [value]

    def rng_state_dict(self):
        return {
            "generator": self.generator.get_state(),
            "timestep_generator": self.timestep_generator.get_state(),
            "sp_size": self._sp_size,
        }

    def load_rng_state_dict(self, state):
        # Older Qwen-Image 2.1 checkpoints were written without sequence parallelism.
        if state.get("sp_size", 1) != self._sp_size:
            raise ValueError(
                "Qwen-Image 2.1 cannot resume with a different sequence-parallel group size. "
                "Start a new run from the exported model weights when changing the SP group size."
            )
        self.generator.set_state(state["generator"].cpu())
        if "timestep_generator" in state:
            self.timestep_generator.set_state(state["timestep_generator"].cpu())

    def _split_image_inputs(self, inputs, outputs, images):
        samples = self._as_list(inputs)
        if not samples or len(samples) != len(images):
            raise ValueError("Qwen-Image 2.1 needs matching nonempty batches of inputs and images.")
        if outputs is not None and len(outputs) != len(samples):
            raise ValueError("Input and output sample counts differ.")
        result = []
        for index, (entries, sample_images) in enumerate(zip(samples, images)):
            if isinstance(entries, str) and not self.config.enable_edit:
                entries, sample_outputs = [("text", entries)], [("image", None)]
            else:
                sample_outputs = outputs[index] if outputs is not None else None
            if not isinstance(entries, (list, tuple)) or not isinstance(sample_outputs, (list, tuple)):
                raise ValueError("Inputs/outputs must contain (modality, value) pairs.")
            texts, count = [], 0
            for entry in entries:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    raise ValueError("Inputs must contain (modality, value) pairs.")
                modality, value = entry
                if modality == "text" and isinstance(value, str):
                    texts.append(value)
                elif modality == "image" and value is None:
                    count += 1
                else:
                    raise ValueError("Qwen-Image 2.1 supports text and image placeholders only.")
            if (
                len(texts) != 1
                or len(sample_outputs) != 1
                or not isinstance(sample_outputs[0], (list, tuple))
                or tuple(sample_outputs[0]) != ("image", None)
            ):
                raise ValueError("Each sample requires one prompt and one output image.")
            if self.config.enable_edit != (count > 0):
                raise ValueError("enable_edit must match the presence of reference images in the sample.")
            sample_images = self._as_list(sample_images)
            if len(sample_images) != count + 1:
                raise ValueError("Images must follow reference placeholders, then the target placeholder.")
            result.append((texts[0], sample_images[:-1], sample_images[-1]))
        return result

    def _prepare_image(self, image, *, target_size=None):
        if not isinstance(image, Image.Image):
            raise ValueError("Qwen-Image 2.1 expects PIL images loaded with alpha preserved.")
        image = resize_qwen_image21_training_image(
            image, height=self.config.height, width=self.config.width, max_pixels=self.config.max_pixels
        )
        if target_size is not None:
            size = self.processor.image_processor.size
            min_pixels = size.get("shortest_edge") if isinstance(size, dict) else getattr(size, "shortest_edge", None)
            image = resize_qwen_image21_reference_image(image, target_size=target_size, min_pixels=min_pixels)
        return image

    def _encode_prompt(self, prompt, references, reference_shapes):
        """Encode one interleaved prompt using the last decoder block's pre-norm states."""
        image_slots = " ".join(
            f"<image{i}><|vision_start|><|image_pad|><|vision_end|>" for i in range(1, len(references) + 1)
        )
        prompt = prompt or " "
        text = _PROMPT_TEMPLATE.format(references=image_slots, prompt=prompt)
        processor_kwargs = {"text": [text], "padding": True, "return_tensors": "pt"}
        if references:
            rgb_references = []
            for image in references:
                white = Image.new("RGB", image.size, (255, 255, 255))
                white.paste(image, mask=image.getchannel("A"))
                rgb_references.append(white)
            processor_kwargs["images"] = rgb_references
        model_inputs = self.processor(**processor_kwargs)
        if references:
            vision_sizes = [math.prod(shape) for shape in model_inputs.image_grid_thw.tolist()]
            latent_sizes = [math.prod(shape) for shape in reference_shapes]
            if vision_sizes != latent_sizes:
                raise ValueError(
                    "Qwen3-VL and VAE reference token counts differ after resizing. "
                    "Adjust the reference aspect ratio or training resolution."
                )
        image_shift = sum(max(height, width) for _, height, width in reference_shapes)
        text_budget = _MAX_TEXT_POSITIONS - 1 - image_shift + self._system_tokens
        text_mask = model_inputs.attention_mask[0].bool() & model_inputs.input_ids[0].ne(self._image_token_id)
        overflow = int(text_mask.sum()) - text_budget
        if overflow > 0:
            # The processor expands image-pad tokens. All other tokens keep their tokenizer order.
            tokens = self.processor.tokenizer(text, return_offsets_mapping=True)
            prompt_end = len(text) - len(_PROMPT_TAIL)
            prompt_start = prompt_end - len(prompt)
            within_prompt = [
                prompt_start <= start < end <= prompt_end
                for token, (start, end) in zip(tokens.input_ids, tokens.offset_mapping, strict=True)
                if token != self._image_token_id
            ]
            text_positions = text_mask.nonzero(as_tuple=True)[0]
            if sum(within_prompt) < overflow:
                raise ValueError(
                    "Qwen-Image 2.1 reference grids and fixed prompt tokens exceed the RoPE position budget."
                )
            prompt_positions = text_positions[
                torch.tensor(within_prompt, dtype=torch.bool, device=text_positions.device)
            ]
            model_inputs.attention_mask[0, prompt_positions[-overflow:]] = 0

        positions = model_inputs.attention_mask[0].nonzero(as_tuple=True)[0][self._system_tokens :]
        image_mask = model_inputs.input_ids.index_select(1, positions).eq(self._image_token_id)
        model_inputs = model_inputs.to(self.text_encoder.device)
        encoder_inputs = {"input_ids": model_inputs.input_ids, "attention_mask": model_inputs.attention_mask}
        if references:
            encoder_inputs.update(pixel_values=model_inputs.pixel_values, image_grid_thw=model_inputs.image_grid_thw)
        if "mm_token_type_ids" in model_inputs:
            encoder_inputs["mm_token_type_ids"] = model_inputs.mm_token_type_ids

        # The checkpoint consumes pre-norm features. Capture them directly from
        # Qwen3-VL's backbone and skip the language modeling head and KV cache.
        backbone = self.text_encoder.model
        hidden_states = None

        def capture_pre_norm(_module, args):
            nonlocal hidden_states
            hidden_states = args[0]

        with backbone.language_model.norm.register_forward_pre_hook(capture_pre_norm):
            backbone(**encoder_inputs, use_cache=False)
        embeddings = hidden_states.index_select(1, positions.to(hidden_states.device))
        return embeddings, image_mask

    def _encode_image(self, image):
        pixels = torch.from_numpy(np.array(image, dtype=np.float32)).to(device=self.vae.device, dtype=self.vae.dtype)
        # Scale in the VAE compute dtype, matching DiffSynth's preprocessing order.
        pixels = (pixels * (2 / 255) + (-1)).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
        moments = self.vae(pixels)
        return moments, (1, *moments.shape[-2:])

    @torch.no_grad()
    def get_condition(self, inputs, images, outputs=None, **kwargs) -> dict[str, Any]:
        if self.vae is None:
            raise RuntimeError("Offline training cannot encode raw inputs; run offline_embedding first.")
        condition = {
            key: []
            for key in (
                "condition_version",
                "condition_fingerprint",
                "latents",
                "encoder_hidden_states",
                "encoder_hidden_states_mask",
                "img_mask",
                "img_shapes",
                "edit_latents",
                "edit_img_shapes",
            )
        }
        # Per-sample encoding handles different reference layouts without mixing masks.
        for prompt, references, target in self._split_image_inputs(inputs, outputs, images):
            target = self._prepare_image(target)
            references = [self._prepare_image(image, target_size=target.size) for image in references]
            reference_params, reference_shapes = [], []
            for image in references:
                params, shape = self._encode_image(image)
                reference_params.append(params)
                reference_shapes.append(shape)
            embeddings, image_mask = self._encode_prompt(prompt, references, reference_shapes)
            if self.config.max_sequence_length is not None and embeddings.shape[1] > self.config.max_sequence_length:
                raise ValueError(
                    f"Encoded prompt length {embeddings.shape[1]} exceeds max_sequence_length="
                    f"{self.config.max_sequence_length}; increase the limit. Image slots cannot be truncated."
                )
            target_params, target_shape = self._encode_image(target)
            condition["condition_version"].append(QWEN_IMAGE21_CONDITION_VERSION)
            condition["condition_fingerprint"].append(self.condition_fingerprint)
            condition["latents"].append(target_params)
            condition["encoder_hidden_states"].append(embeddings)
            # Each encoder call removes padding from one sample.
            condition["encoder_hidden_states_mask"].append(None)
            # Keep prompt layout on the host when DiTTrainer moves cached tensors to the accelerator.
            condition["img_mask"].append(image_mask.numpy())
            condition["img_shapes"].append([target_shape])
            condition["edit_latents"].append(reference_params)
            condition["edit_img_shapes"].append(reference_shapes)
        return condition

    def _pack_posterior(self, parameters):
        if parameters.ndim != 5 or parameters.shape[:3] != (1, 128, 1):
            raise ValueError("Qwen-Image 2.1 cache requires raw VAE posterior parameters [1, 128, 1, H, W].")
        if any(size % 2 for size in parameters.shape[-2:]):
            raise ValueError("Latent height and width must be even to match Qwen3-VL image slots.")
        # The official reference-image encoding uses the posterior mode. Use the
        # same deterministic convention for targets; randomness belongs to FM noise/t.
        latent = parameters[:, :64].to(self.generator.device)
        key = (latent.device, latent.dtype)
        if key not in self._latent_stats:
            stats = torch.tensor(
                [self.vae_config["latents_mean"], self.vae_config["latents_std"]], dtype=torch.float32, device="cpu"
            )
            self._latent_stats[key] = stats.to(latent).view(2, 1, 64, 1, 1, 1).unbind()
        mean, std = self._latent_stats[key]
        latent = (latent - mean) / std
        return latent.flatten(2).transpose(1, 2), (1, parameters.shape[-2], parameters.shape[-1])

    def _sample_training_inputs(self, target, target_shape):
        _, height, width = target_shape
        latent = target.transpose(1, 2).unflatten(2, (height, width))
        index = torch.randint(len(self._timesteps), (1,), device="cpu", generator=self.timestep_generator)
        timestep = self._timesteps[index].to(torch.bfloat16)
        # DiffSynth looks up sigma and the loss weight after rounding the raw time to BF16.
        nearest = (self._timesteps - timestep).abs().argmin()
        sigma = self._sigmas[nearest]
        noise = torch.empty_like(latent).normal_(generator=self.generator)
        noisy_latent = (1 - sigma) * latent + sigma * noise
        velocity = noise - latent
        return (
            noisy_latent.flatten(2).transpose(1, 2),
            velocity.flatten(2).transpose(1, 2),
            timestep.to(latent.device) / _TRAINING_TIME_SCALE,
            self._loss_weights[nearest],
        )

    @torch.no_grad()
    def process_condition(
        self,
        latents,
        encoder_hidden_states,
        img_shapes,
        img_mask,
        encoder_hidden_states_mask=None,
        edit_latents=None,
        edit_img_shapes=None,
        condition_version=None,
        condition_fingerprint=None,
        **kwargs,
    ):
        latents = self._as_list(latents)
        count = len(latents)
        versions = self._as_list(condition_version)
        if len(versions) != count or any(version not in (2, QWEN_IMAGE21_CONDITION_VERSION) for version in versions):
            raise ValueError("Incompatible Qwen-Image 2.1 condition cache. Regenerate it with offline_embedding.")
        if self._as_list(condition_fingerprint) != [self.condition_fingerprint] * count:
            raise ValueError(
                "Qwen-Image 2.1 cache encoder or preprocessing mismatch. Regenerate it with offline_embedding."
            )
        fields = [
            self._as_list(encoder_hidden_states),
            self._as_list(img_shapes),
            self._as_list(img_mask),
            self._as_list(encoder_hidden_states_mask, count),
            self._as_list(edit_latents, count),
            self._as_list(edit_img_shapes, count),
        ]
        if not count or any(len(field) != count for field in fields):
            raise ValueError("Every Qwen-Image 2.1 cache field must have the same nonzero sample count.")
        result = {
            key: []
            for key in (
                "hidden_states",
                "timestep",
                "encoder_hidden_states",
                "encoder_hidden_states_mask",
                "img_shapes",
                "img_mask",
                "training_target",
                "latents",
                "loss_weight",
            )
        }
        for parameters, context, shapes, image_mask, context_mask, refs, ref_shapes in zip(latents, *fields):
            target, target_shape = self._pack_posterior(parameters)
            if [tuple(shape) for shape in shapes] != [target_shape]:
                raise ValueError("Cached target img_shapes does not match its VAE posterior grid.")
            if context.ndim != 3 or context.shape[0] != 1 or image_mask.shape != context.shape[:2]:
                raise ValueError("Cached prompt embeddings/mask must have shape [1, S, D] / [1, S].")
            if context_mask is not None and context_mask.shape != context.shape[:2]:
                raise ValueError("Cached encoder_hidden_states_mask must match the prompt length.")
            refs, ref_shapes = refs or [], ref_shapes or []
            if len(refs) != len(ref_shapes) or self.config.enable_edit != bool(refs):
                raise ValueError("Cached reference images must match edit_img_shapes and enable_edit.")
            packed_refs = []
            for params, shape in zip(refs, ref_shapes):
                packed, actual_shape = self._pack_posterior(params)
                if tuple(shape) != actual_shape:
                    raise ValueError("Cached reference grid does not match its VAE posterior.")
                packed_refs.append(packed)
            if torch.is_tensor(image_mask):  # Legacy version 2 cache.
                image_mask = image_mask.to(device="cpu", dtype=torch.bool).numpy()
            prompt_segments(image_mask[0].tolist(), ref_shapes)
            noisy_target, velocity, timestep, weight = self._sample_training_inputs(target, target_shape)
            result["loss_weight"].append(weight)
            result["hidden_states"].append(
                torch.cat([*packed_refs, noisy_target], dim=1) if packed_refs else noisy_target
            )
            result["training_target"].append(velocity)
            result["latents"].append(target)
            result["timestep"].append(timestep)
            result["encoder_hidden_states"].append(context.to(target.device))
            result["encoder_hidden_states_mask"].append(
                None if context_mask is None else context_mask.to(target.device)
            )
            result["img_shapes"].append([*[tuple(shape) for shape in ref_shapes], target_shape])
            # FSDP moves tensor arguments to its compute device, so keep the full layout on the host.
            target_slots = np.ones((1, math.prod(target_shape) // TOKENS_PER_SLOT), dtype=np.bool_)
            result["img_mask"].append(np.concatenate((image_mask, target_slots), axis=1))
        return result
