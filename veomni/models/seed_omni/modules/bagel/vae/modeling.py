"""BAGEL latent VAE module.

Tensor call-sites:
* ``bagel_vae.encode`` maps normalized image tensors to scaled latent grids.
* ``bagel_vae.decode`` maps generated latent grids to decoded image tensors.

The VAE module is a codec boundary only. Flow timestep/noise sampling, latent
patchification, packed MoT indexes, and conversation-carrier mutation belong to
the Bagel VAE module mixin and downstream Bagel nodes.

``encode_context()`` (image-understanding VAE encode) and ``decode_generated()``
(final generated-latent decode) are the FSM generation-node methods, native here
so pure HF inference (no accelerated mixins) can run BAGEL's generation graphs.
"""

from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from typing import Any

import torch
import torch.distributed
import torch.distributed as dist
import torch.nn as nn
from einops import rearrange
from torch import Tensor

from veomni.utils.device import get_device_id, get_device_type

from ......distributed.parallel_state import get_parallel_state
from ......distributed.sequence_parallel import gather_outputs
from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.offline_encoding_mixin import OfflineEncodingMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from ..sources import BAGEL_CONTEXT_KEY, BAGEL_GENERATED_LATENT, BAGEL_PHASE_KEY, BAGEL_VAE_CONTEXT
from .configuration import BagelVAEConfig
from .processing import (
    BAGEL_VAE_PIXEL_SHAPE,
    BAGEL_VAE_POSTERIOR,
    BagelVAEPreprocessor,
    BagelVAEProcessor,
    crop_latent_to_image_shape,
    unpad_vae_item_pixel_values,
)


def select_bagel_vae_context_items(
    conversation_list: list[list[ConversationItem]] | None,
    *,
    exclude_dummy: bool = False,
) -> list[ConversationItem]:
    """Select VAE context image items (training includes dummies; inference skips them)."""
    if conversation_list is None:
        raise ValueError("BagelVAE requires conversation_list to select VAE context items.")

    items = list(iter_desired_items(conversation_list, types=["image"], meta={BAGEL_CONTEXT_KEY: [BAGEL_VAE_CONTEXT]}))
    if exclude_dummy:
        return [item for item in items if not item.is_dummy]
    return items


class InferenceMixin:
    """FSM ``encode_context`` / ``decode_generated`` — HF ``GenerationMixin`` analog.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`BagelVAE`'s bases for consistency with every other module's
    native / accelerated split (see ``janus/llama/modeling.py`` for the full
    MRO rationale where a competing no-op default exists — this module
    doesn't override ``reset_local_inference_state`` / ``finalize`` so there
    is nothing to shadow here).
    """

    def encode_context(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """FSM node: encode image-understanding context images into VAE latents."""
        del generation_kwargs, kwargs
        if conversation_list is None:
            return {"conversation_list": conversation_list}

        batched = [conversation_list]
        image_items = select_bagel_vae_context_items(batched, exclude_dummy=True)
        if not image_items:
            return {"conversation_list": conversation_list}

        self._sp_encode_count = None
        self._sp_latent_shapes = None
        pixel_values = [
            unpad_vae_item_pixel_values(item).to(device=self.device, dtype=self.dtype, non_blocking=True)
            for item in image_items
        ]
        outputs = self.encode(pixel_values=pixel_values)
        for image_item, latent in zip(image_items, outputs["latents"], strict=True):
            image_item.value = latent.to(device=self.device, dtype=self.dtype)
            image_item.meta[BAGEL_CONTEXT_KEY] = BAGEL_VAE_CONTEXT
        return {"conversation_list": conversation_list}

    def decode_generated(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """FSM node: decode the flow connector's completed latent into a PIL image."""
        del generation_kwargs, kwargs
        if conversation_list is None:
            return {"conversation_list": conversation_list}

        batched = [conversation_list]
        decode_items = self._select_vae_decode_items(batched)
        if not decode_items:
            return {"conversation_list": conversation_list}

        latents = []
        for item in decode_items:
            latents.append(
                item.value.detach().squeeze(0)
                if item.value.dim() == 4 and item.value.shape[0] == 1
                else item.value.detach()
            )
        latents = torch.stack(latents, dim=0).to(device=self.device, dtype=self.dtype)

        outputs = self.decode(latents=latents)
        pixel_values = outputs["pixel_values"]
        for item, image in zip(decode_items, pixel_values, strict=True):
            item.type = "image"
            item.value = image.to(device=self.device, dtype=self.dtype)
        if self._image_processor is None:
            raise RuntimeError(
                "BagelVAE: cannot postprocess decoded image — no image processor was "
                "loaded. Ensure `preprocessor_config.json` ships next to the weights."
            )
        return {
            "conversation_list": conversation_list,
            "generated": {"type": "image", "value": self._image_processor.postprocess(pixel_values[-1])[0]},
        }

    def _select_vae_decode_items(
        self, conversation_list: list[list[ConversationItem]] | None
    ) -> list[ConversationItem]:
        """Select non-dummy ``generated_latent`` output items for VAE image decoding."""
        if conversation_list is None:
            raise ValueError("BagelVAE decode requires conversation_list to select latent items.")

        # Final image decode consumes the completed latent emitted by the flow connector.
        decode_items: list[ConversationItem] = []
        for item in iter_desired_items(
            conversation_list, types=["output"], meta={BAGEL_PHASE_KEY: [BAGEL_GENERATED_LATENT]}
        ):
            if not item.is_dummy:
                decode_items.append(item)
        return decode_items


class BagelVAEOfflineMixin(OfflineEncodingMixin):
    """Offline-cache tensor endpoints and training-graph hooks for VAE encode / process."""

    config: BagelVAEConfig
    device: torch.device
    dtype: torch.dtype
    _conversation_carrier: list[list[ConversationItem]] | None
    _encode_items: list[ConversationItem]
    _sp_encode_count: int | None

    def offline_encode(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor],
        *,
        align_passes: bool = False,
        **kwargs: object,
    ) -> dict[str, Any]:
        """Encode ``pixel_values`` into ``(mean, logvar)`` posterior tensor(s) for offline caching."""
        del kwargs
        if isinstance(pixel_values, list):
            posteriors = self._encode_posterior_list(pixel_values, align_passes=align_passes)
            return {"encoded_cache": [torch.cat(posterior, dim=0).to(dtype=self.dtype) for posterior in posteriors]}

        pixel_values = pixel_values.to(device=self._encoder_device, dtype=self.dtype)
        with self._runtime_context(pixel_values):
            posterior = self._encode_posterior(pixel_values)
        return {"encoded_cache": torch.cat(posterior, dim=1).to(dtype=self.dtype)}

    def online_process(
        self,
        encoded_cache: torch.Tensor | list[torch.Tensor],
        **kwargs: object,
    ) -> dict[str, Any]:
        """Sample scaled latent grids from cached ``(mean, logvar)`` posteriors without running the encoder."""
        del kwargs
        z_channels = int(self.config.z_channels)
        is_batched_tensor = (
            torch.is_tensor(encoded_cache)
            and encoded_cache.dim() == 4
            and int(encoded_cache.shape[1]) == 2 * z_channels
        )
        if is_batched_tensor:
            cache_items = [row.reshape(2, z_channels, *row.shape[-2:]) for row in encoded_cache]
        elif isinstance(encoded_cache, list):
            cache_items = encoded_cache
        else:
            cache_items = [encoded_cache]

        latents = []
        for cache in cache_items:
            posterior, is_item_cache = _posterior_from_cache(cache, z_channels=z_channels)
            latent = self._sample_scaled_latents(posterior)
            if is_item_cache:
                latent = latent.squeeze(0)
            latents.append(latent.to(dtype=cache.dtype))
        if is_batched_tensor:
            return {"latents": torch.stack(latents, dim=0)}
        return {"latents": latents}

    @post_forward("offline_encode")
    def offline_encode_post(self, encoded_cache: torch.Tensor | list[torch.Tensor]) -> dict[str, Any]:
        """Gather SP shards, crop cached posteriors to each image's shape, and store on carrier items."""
        if get_parallel_state().sp_size > 1:
            if isinstance(encoded_cache, list):
                encoded_cache = self._gather_encode_output_list(encoded_cache)
            else:
                encoded_cache = self._gather_encode_output(encoded_cache)

        conversation = self._conversation_carrier
        encode_items = self._encode_items
        self._conversation_carrier = None
        self._encode_items = []
        self._sp_encode_count = None
        self._sp_latent_shapes = None

        z_channels = int(self.config.z_channels)
        for item, cache_tensor in zip(encode_items, encoded_cache, strict=True):
            item.type = "image"
            if not isinstance(encoded_cache, list):
                cache_tensor = crop_latent_to_image_shape(
                    cache_tensor,
                    item.meta.get(BAGEL_VAE_PIXEL_SHAPE),
                    downsample=int(self.config.downsample),
                )
            if cache_tensor.dim() == 3 and int(cache_tensor.shape[0]) == 2 * z_channels:
                cache_tensor = cache_tensor.reshape(2, z_channels, *cache_tensor.shape[-2:])
            item.value = cache_tensor.detach().to(device=self.device, dtype=self.dtype)
            item.meta[BAGEL_CONTEXT_KEY] = BAGEL_VAE_CONTEXT
            item.meta[BAGEL_VAE_POSTERIOR] = True
        return {"conversation_list": conversation}

    @pre_forward("online_process")
    def online_process_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Collect cached posterior tensors from VAE context items for ``online_process``."""
        del kwargs
        self._conversation_carrier = conversation_list
        self._encode_items = []
        self._sp_encode_count = None

        self._encode_items = select_bagel_vae_context_items(conversation_list)
        encoded_cache: list[torch.Tensor] = []
        for item in self._encode_items:
            cache = item.value
            if not torch.is_tensor(cache):
                raise ValueError("BAGEL VAE online_process requires tensor posterior cache.")
            encoded_cache.append(cache.detach().to(device=self._online_process_device()))
        return {"encoded_cache": encoded_cache}

    def _online_process_dtype(self) -> torch.dtype:
        """Resolve the target dtype for ``online_process`` when the VAE is built on meta."""
        config_dtype = getattr(self.config, "dtype", None) or getattr(self.config, "torch_dtype", None)
        if isinstance(config_dtype, torch.dtype):
            return config_dtype
        if isinstance(config_dtype, str) and hasattr(torch, config_dtype):
            dtype = getattr(torch, config_dtype)
            if isinstance(dtype, torch.dtype):
                return dtype
        return torch.get_default_dtype()

    def _online_process_device(self) -> torch.device:
        """Resolve the target device for ``online_process`` when the VAE is built on meta."""
        device_type = get_device_type()
        if device_type == "cpu":
            return torch.device("cpu")
        return torch.device(device_type, get_device_id())


class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks — depends on :class:`BagelVAE` modeling APIs."""

    config: BagelVAEConfig
    device: torch.device
    dtype: torch.dtype
    _conversation_carrier: list[list[ConversationItem]] | None
    _encode_items: list[ConversationItem]
    _sp_encode_count: int | None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: list[list[ConversationItem]] | None = None
        self._encode_items: list[ConversationItem] = []
        self._sp_encode_count: int | None = None
        self._sp_latent_shapes: list[tuple[int, int]] | None = None

    @pre_forward("encode", "offline_encode")
    def encode_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Collect unpadded VAE context images and slice across Ulysses SP ranks if enabled."""
        del kwargs
        self._conversation_carrier = conversation_list

        self._encode_items = select_bagel_vae_context_items(conversation_list)

        self._metric_meter_stash_latent_tokens(self._vae_latent_token_lengths())

        pixel_values = [
            unpad_vae_item_pixel_values(item).to(device=self.device, dtype=self.dtype, non_blocking=True)
            for item in self._encode_items
        ]
        ps = get_parallel_state()
        if ps.sp_size == 1:
            self._sp_encode_count = None
            self._sp_latent_shapes = None
            return {"pixel_values": pixel_values, "align_passes": True}

        if ps.cp_size != 1:
            raise ValueError(f"BAGEL VAE training supports Ulysses groups only; got cp_size={ps.cp_size}.")

        self._sp_encode_count = len(pixel_values)
        if self._sp_encode_count == 0:
            raise ValueError("BAGEL VAE SP requires at least one real or dummy image.")

        pad_count = (-self._sp_encode_count) % ps.sp_size
        padded_pixels = pixel_values + [pixel_values[-1]] * pad_count
        ds = max(int(self.config.downsample), 1)
        self._sp_latent_shapes = [(int(image.shape[-2]) // ds, int(image.shape[-1]) // ds) for image in padded_pixels]
        per_rank = len(padded_pixels) // ps.sp_size
        start = ps.sp_rank * per_rank
        return {"pixel_values": padded_pixels[start : start + per_rank], "align_passes": True}

    @post_forward("encode", "online_process")
    def encode_post(self, latents: torch.Tensor | list[torch.Tensor]) -> dict[str, Any]:
        """Gather SP posterior shards, sample scaled latents after gather, and write latents onto conversation items."""
        if self._sp_encode_count is not None and get_parallel_state().sp_size > 1:
            if isinstance(latents, list):
                gathered_cache = self._gather_encode_output_list(latents)
                latents = self._sample_posteriors_list(gathered_cache)
            else:
                gathered_cache = self._gather_encode_output(latents)
                latents = self._sample_posterior_tensor(gathered_cache, self._encode_items)

        conversation = self._conversation_carrier
        encode_items = self._encode_items
        self._conversation_carrier = None
        self._encode_items = []
        self._sp_encode_count = None
        self._sp_latent_shapes = None

        if isinstance(latents, list):
            for item, latent in zip(encode_items, latents, strict=True):
                item.type = "image"
                item.value = latent
                item.meta[BAGEL_CONTEXT_KEY] = BAGEL_VAE_CONTEXT
        else:
            for item, latent in zip(encode_items, latents, strict=True):
                item.type = "image"
                latent = crop_latent_to_image_shape(
                    latent,
                    item.meta.get(BAGEL_VAE_PIXEL_SHAPE),
                    downsample=int(self.config.downsample),
                )
                item.value = latent
                item.meta[BAGEL_CONTEXT_KEY] = BAGEL_VAE_CONTEXT
        return {"conversation_list": conversation}

    def _sample_posteriors_list(self, encoded_cache: list[torch.Tensor]) -> list[torch.Tensor]:
        """Sample scaled latents in batch order from gathered ``(mean, logvar)`` posteriors."""
        z_channels = int(self.config.z_channels)
        latents: list[torch.Tensor] = []
        for cache in encoded_cache:
            if cache.dim() == 3 and int(cache.shape[0]) == 2 * z_channels:
                cache = cache.reshape(2, z_channels, *cache.shape[-2:])
            posterior, is_item_cache = _posterior_from_cache(cache, z_channels=z_channels)
            with self._runtime_context(posterior[0]):
                latent = self._sample_scaled_latents(posterior)
            if is_item_cache:
                latent = latent.squeeze(0)
            latents.append(latent.to(dtype=cache.dtype))
        return latents

    def _sample_posterior_tensor(
        self,
        encoded_cache: torch.Tensor,
        encode_items: list[ConversationItem],
    ) -> list[torch.Tensor]:
        """Crop and sample scaled latents in batch order from a gathered 4-D posterior tensor."""
        z_channels = int(self.config.z_channels)
        cropped_caches: list[torch.Tensor] = []
        for item, cache_tensor in zip(encode_items, encoded_cache, strict=True):
            cache_tensor = crop_latent_to_image_shape(
                cache_tensor,
                item.meta.get(BAGEL_VAE_PIXEL_SHAPE),
                downsample=int(self.config.downsample),
            )
            if cache_tensor.dim() == 3 and int(cache_tensor.shape[0]) == 2 * z_channels:
                cache_tensor = cache_tensor.reshape(2, z_channels, *cache_tensor.shape[-2:])
            cropped_caches.append(cache_tensor)
        return self._sample_posteriors_list(cropped_caches)

    def _gather_encode_output(self, output: torch.Tensor) -> torch.Tensor:
        """All-gather batch-sharded VAE outputs across the SP group and trim SP batch padding."""
        if self._sp_encode_count is None:
            raise RuntimeError("BAGEL VAE SP image count was not initialized.")
        output = gather_outputs(output, gather_dim=0, group=get_parallel_state().sp_group)
        return output.narrow(0, 0, self._sp_encode_count)

    def _gather_encode_output_list(self, outputs: list[torch.Tensor]) -> list[torch.Tensor]:
        """All-gather variable-shape per-image VAE outputs across the SP group and trim SP padding."""
        if self._sp_encode_count is None or self._sp_latent_shapes is None:
            raise RuntimeError("BAGEL VAE SP image shapes were not initialized.")
        ps = get_parallel_state()
        per_rank = len(self._sp_latent_shapes) // ps.sp_size
        if len(outputs) != per_rank:
            raise RuntimeError(f"BAGEL VAE SP local output count mismatch: expected {per_rank}, got {len(outputs)}.")
        leading_shape = tuple(int(dim) for dim in outputs[0].shape[:-2])
        leading_numel = math.prod(leading_shape)
        rank_numels = [
            sum(
                leading_numel * height * width
                for height, width in self._sp_latent_shapes[rank * per_rank : (rank + 1) * per_rank]
            )
            for rank in range(ps.sp_size)
        ]
        max_rank_numel = max(rank_numels)
        flat_local = torch.cat([tensor.reshape(-1) for tensor in outputs], dim=0)
        if int(flat_local.numel()) < max_rank_numel:
            flat_local = torch.nn.functional.pad(flat_local, (0, max_rank_numel - int(flat_local.numel())))
        gathered = gather_outputs(flat_local.unsqueeze(0), gather_dim=0, group=ps.sp_group)

        restored: list[torch.Tensor] = []
        for rank in range(ps.sp_size):
            offset = 0
            rank_flat = gathered[rank]
            for height, width in self._sp_latent_shapes[rank * per_rank : (rank + 1) * per_rank]:
                numel = leading_numel * height * width
                restored.append(rank_flat[offset : offset + numel].reshape(*leading_shape, height, width))
                offset += numel
                if len(restored) == self._sp_encode_count:
                    return restored
        return restored

    def _vae_latent_token_lengths(self) -> list[int]:
        """Compute the unpadded latent grid token count per encoded image for FLOPs metering."""
        # Latent tokens per image = (H // ds) * (W // ds), using the real pixel shape
        ds = max(int(self.config.downsample), 1)
        lengths: list[int] = []
        for item in self._encode_items:
            shape = item.meta.get(BAGEL_VAE_PIXEL_SHAPE)
            if torch.is_tensor(shape):
                dims = shape.detach().reshape(-1).tolist()
                height, width = int(dims[0]), int(dims[1])
            else:
                height, width = int(item.value.shape[-2]), int(item.value.shape[-1])
            lengths.append((height // ds) * (width // ds))
        return lengths

    def _metric_meter_stash_latent_tokens(self, lengths: list[int]) -> None:
        # currently use the same counts for encode and offline_encode
        self.metric_meter_set_seqlens("encode", lengths)
        self.metric_meter_set_seqlens("offline_encode", lengths)


class MeterMixin(MetricMeterMixin):
    """Per-module training meter for BAGEL's latent VAE codec (FLUX-style conv AE)."""

    config: BagelVAEConfig

    def estimate_flops(self, seqlens: list[int]) -> float:
        """Estimate TFLOPs for the FLUX-style convolutional VAE encoder over ``seqlens``."""
        cfg = self.config

        if getattr(cfg, "freeze", True):
            return 0.0

        ch = int(cfg.ch)
        ch_mult = [int(m) for m in cfg.ch_mult]
        in_ch_mult = [1, *ch_mult]
        num_res = len(ch_mult)
        num_res_blocks = int(cfg.num_res_blocks)
        in_channels = int(cfg.in_channels)
        z_channels = int(cfg.z_channels)

        # Conv MACs per latent token (linear term): area(level i) = N · 4**(num_res-1-i).
        def area_factor(level: int) -> int:
            return 4 ** (num_res - 1 - level)

        lin_macs_per_token = in_channels * ch * 9 * area_factor(0)  # conv_in (3×3)

        for i in range(num_res):
            af = area_factor(i)
            block_in = ch * in_ch_mult[i]
            block_out = ch * ch_mult[i]
            for j in range(num_res_blocks):
                cin = block_in if j == 0 else block_out
                lin_macs_per_token += cin * block_out * 9 * af  # ResnetBlock.conv1
                lin_macs_per_token += block_out * block_out * 9 * af  # ResnetBlock.conv2
                if j == 0 and block_in != block_out:
                    lin_macs_per_token += block_in * block_out * af  # 1×1 nin_shortcut
            if i != num_res - 1:
                # Strided Downsample (3×3) emits the next level's spatial area.
                lin_macs_per_token += block_out * block_out * 9 * area_factor(i + 1)

        # Mid block at the latent resolution (area factor 1): two ResnetBlocks + AttnBlock.
        bc = ch * ch_mult[-1]
        lin_macs_per_token += 4 * (bc * bc * 9)  # block_1 + block_2 (conv1 + conv2 each)
        lin_macs_per_token += 4 * (bc * bc)  # attn q/k/v/proj_out are 1×1 convs
        lin_macs_per_token += bc * (2 * z_channels) * 9  # conv_out (3×3)

        tokens = sum(seqlens)
        # Mid self-attention (single head, dim = bc): QK^T + attn·V ⇒ 2·N**2·bc MACs.
        attn_macs = sum(2 * (n * n) * bc for n in seqlens)

        total_macs = lin_macs_per_token * tokens + attn_macs
        return 6 * total_macs / 1e12

    config: BagelVAEConfig


class BagelVAE(BagelVAEOfflineMixin, TrainingMixin, MeterMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    config_class = BagelVAEConfig
    image_processor_class = BagelVAEProcessor
    preprocessor_class = BagelVAEPreprocessor
    base_model_prefix = "bagel_vae"
    main_input_name = "pixel_values"
    _no_split_modules: list[str] = []
    # No block-level FSDP units: the whole VAE is one wrap target. It is a frozen
    # conv stack in the shipped recipes (``config.freeze``), so sharding it at
    # ``ResnetBlock`` granularity would add collectives and peak memory for a
    # module that receives no gradient.
    supports_gradient_checkpointing = False

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # The VAE uses fixed local torch SDPA in its mid-block, with no HF backend dispatch.
        return attn_implementation

    def __init__(self, config: BagelVAEConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.encoder = Encoder(
            resolution=config.resolution,
            in_channels=config.in_channels,
            ch=config.ch,
            ch_mult=config.ch_mult,
            num_res_blocks=config.num_res_blocks,
            z_channels=config.z_channels,
        )
        self.decoder = Decoder(
            resolution=config.resolution,
            in_channels=config.in_channels,
            ch=config.ch,
            out_ch=config.out_ch,
            ch_mult=config.ch_mult,
            num_res_blocks=config.num_res_blocks,
            z_channels=config.z_channels,
        )
        self._image_processor: BagelVAEProcessor | None = None
        self.post_init()

    def freeze_model(self) -> None:
        """Set the VAE to eval mode and disable gradients when ``config.freeze`` is true."""
        if self.config.freeze:
            self.eval()
            self.requires_grad_(False)

    @property
    def _encoder_device(self) -> torch.device:
        return self.encoder.conv_in.weight.device

    @property
    def _decoder_device(self) -> torch.device:
        return self.decoder.conv_in.weight.device

    @contextmanager
    def _runtime_context(self, tensor: torch.Tensor):
        """Enter ``no_grad`` (when frozen) and autocast for VAE encoder/decoder execution."""
        grad_context = torch.enable_grad()
        if self.config.freeze:
            grad_context = torch.no_grad()

        autocast_context = nullcontext()
        if self.dtype != torch.float32:
            autocast_context = torch.amp.autocast(tensor.device.type, enabled=True, dtype=self.dtype)

        with grad_context, autocast_context:
            yield

    def encode(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor],
        *,
        align_passes: bool = False,
        **kwargs: object,
    ) -> dict[str, Any]:
        """Encode ``pixel_values`` into scaled VAE latent grids.

        Under SP, defer posterior sampling until ``encode_post`` has gathered
        every rank's shard: sampling per rank would draw different noise on each
        and the shards would no longer line up.
        """
        if self._sp_encode_count is not None and get_parallel_state().sp_size > 1:
            return {
                "latents": self.offline_encode(pixel_values=pixel_values, align_passes=align_passes, **kwargs)[
                    "encoded_cache"
                ]
            }
        del kwargs
        if isinstance(pixel_values, list):
            posteriors = self._encode_posterior_list(pixel_values, align_passes=align_passes)
            latents: list[torch.Tensor] = []
            for posterior in posteriors:
                with self._runtime_context(posterior[0]):
                    latents.append(self._sample_scaled_latents(posterior).squeeze(0).to(dtype=self.dtype))
            return {"latents": latents}

        pixel_values = pixel_values.to(device=self._encoder_device, dtype=self.dtype)
        with self._runtime_context(pixel_values):
            posterior = self._encode_posterior(pixel_values)
            latents = self._sample_scaled_latents(posterior)
        return {"latents": latents.to(dtype=self.dtype)}

    def decode(
        self,
        latents: torch.Tensor,
        **kwargs: object,
    ) -> dict[str, Any]:
        """Unscale ``latents`` and decode them back to normalized pixel tensors."""
        del kwargs
        latents = latents.to(device=self._decoder_device, dtype=self.dtype)
        latents = latents / self.config.scale_factor + self.config.shift_factor
        with self._runtime_context(latents):
            pixel_values = self.decoder(latents)
        return {"pixel_values": pixel_values.to(dtype=self.dtype)}

    def _encode_posterior(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.chunk(self.encoder(pixel_values), 2, dim=1)

    def _encode_posterior_list(
        self,
        pixel_values: list[torch.Tensor],
        *,
        min_passes: int = 0,
        align_passes: bool = False,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Encode a list of ``[C, H, W]`` images at their native shapes, batching equal shapes.

        When ``align_passes=True`` (set by the training-graph ``encode_pre`` hook,
        where every rank in the group is guaranteed to participate), align the
        pass count across ``fsdp_group`` / ``sp_group`` first so ranks with
        different shape groupings never desync FSDP collectives. Standalone and
        inference calls leave ``align_passes=False`` and stay rank-local.
        """
        if not pixel_values:
            return []

        if align_passes and dist.is_initialized():
            ps = get_parallel_state()
            shard_group = ps.fsdp_group if ps.fsdp_group is not None else (ps.sp_group if ps.sp_size > 1 else None)
            if shard_group is not None:
                local_shapes = {(int(image.shape[-2]), int(image.shape[-1])) for image in pixel_values}
                passes_tensor = torch.tensor(
                    max(len(local_shapes), min_passes),
                    device=self._encoder_device,
                    dtype=torch.int64,
                )
                dist.all_reduce(passes_tensor, op=dist.ReduceOp.MAX, group=shard_group)
                min_passes = int(passes_tensor.item())

        shape_groups: dict[tuple[int, int], list[int]] = {}
        normalized: list[torch.Tensor] = []
        for idx, image in enumerate(pixel_values):
            if image.dim() == 4 and int(image.shape[0]) == 1:
                image = image.squeeze(0)
            if image.dim() != 3:
                raise ValueError(f"BAGEL VAE expects rank-3 [C, H, W] image tensor, got {tuple(image.shape)}.")
            normalized.append(image)
            shape_key = (int(image.shape[-2]), int(image.shape[-1]))
            shape_groups.setdefault(shape_key, []).append(idx)

        group_indices = list(shape_groups.values())
        posteriors: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(normalized)
        for indices in group_indices:
            batch = torch.stack([normalized[i] for i in indices], dim=0).to(
                device=self._encoder_device, dtype=self.dtype
            )
            with self._runtime_context(batch):
                mean_batch, logvar_batch = self._encode_posterior(batch)
            for idx, mean_i, logvar_i in zip(indices, mean_batch, logvar_batch, strict=True):
                posteriors[idx] = (mean_i.unsqueeze(0), logvar_i.unsqueeze(0))

        if min_passes > len(group_indices):
            dummy_batch = normalized[0].unsqueeze(0).to(device=self._encoder_device, dtype=self.dtype)
            for _ in range(min_passes - len(group_indices)):
                with self._runtime_context(dummy_batch):
                    mean_dummy, logvar_dummy = self._encode_posterior(dummy_batch)
                assert posteriors[0] is not None
                anchor = (mean_dummy.sum() + logvar_dummy.sum()) * 0.0
                posteriors[0] = (posteriors[0][0] + anchor, posteriors[0][1])

        return posteriors  # type: ignore[return-value]

    def _sample_scaled_latents(self, posterior: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        mean, logvar = posterior
        latents = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        return self.config.scale_factor * (latents - self.config.shift_factor)


def swish(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class AttnBlock(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.norm = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)
        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def attention(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.norm(hidden_states)
        query = self.q(hidden_states)
        key = self.k(hidden_states)
        value = self.v(hidden_states)

        batch, channels, height, width = query.shape
        query = rearrange(query, "b c h w -> b 1 (h w) c").contiguous()
        key = rearrange(key, "b c h w -> b 1 (h w) c").contiguous()
        value = rearrange(value, "b c h w -> b 1 (h w) c").contiguous()
        hidden_states = nn.functional.scaled_dot_product_attention(query, key, value)
        return rearrange(hidden_states, "b 1 (h w) c -> b c h w", h=height, w=width, c=channels, b=batch)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.proj_out(self.attention(x))


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if self.in_channels != self.out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        hidden_states = self.norm1(x)
        hidden_states = swish(hidden_states)
        hidden_states = self.conv1(hidden_states)
        hidden_states = self.norm2(hidden_states)
        hidden_states = swish(hidden_states)
        hidden_states = self.conv2(hidden_states)

        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + hidden_states


class Downsample(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        x = nn.functional.pad(x, (0, 1, 0, 1), mode="constant", value=0)
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        x = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(
        self,
        resolution: int,
        in_channels: int,
        ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        z_channels: int,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.conv_in = nn.Conv2d(in_channels, self.ch, kernel_size=3, stride=1, padding=1)

        in_ch_mult = (1,) + tuple(ch_mult)
        self.in_ch_mult = in_ch_mult
        self.down = nn.ModuleList()
        block_in = self.ch
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks):
                block.append(ResnetBlock(in_channels=block_in, out_channels=block_out))
                block_in = block_out
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in)
            self.down.append(down)

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in)

        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_in, 2 * z_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Encode input image tensor ``x`` into ``2 * z_channels`` mean/logvar parameters."""
        hidden_stack = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                block = self.down[i_level].block[i_block]
                hidden_states = (
                    self._gradient_checkpointing_func(block.__call__, hidden_stack[-1])
                    if self.gradient_checkpointing and self.training
                    else block(hidden_stack[-1])
                )
                if len(self.down[i_level].attn) > 0:
                    attn = self.down[i_level].attn[i_block]
                    hidden_states = (
                        self._gradient_checkpointing_func(attn.__call__, hidden_states)
                        if self.gradient_checkpointing and self.training
                        else attn(hidden_states)
                    )
                hidden_stack.append(hidden_states)
            if i_level != self.num_resolutions - 1:
                downsample = self.down[i_level].downsample
                hidden_stack.append(
                    self._gradient_checkpointing_func(downsample.__call__, hidden_stack[-1])
                    if self.gradient_checkpointing and self.training
                    else downsample(hidden_stack[-1])
                )

        hidden_states = hidden_stack[-1]
        if self.gradient_checkpointing and self.training:
            hidden_states = self._gradient_checkpointing_func(self.mid.block_1.__call__, hidden_states)
            hidden_states = self._gradient_checkpointing_func(self.mid.attn_1.__call__, hidden_states)
            hidden_states = self._gradient_checkpointing_func(self.mid.block_2.__call__, hidden_states)
        else:
            hidden_states = self.mid.block_1(hidden_states)
            hidden_states = self.mid.attn_1(hidden_states)
            hidden_states = self.mid.block_2(hidden_states)
        hidden_states = self.norm_out(hidden_states)
        hidden_states = swish(hidden_states)
        return self.conv_out(hidden_states)


class Decoder(nn.Module):
    def __init__(
        self,
        ch: int,
        out_ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        in_channels: int,
        resolution: int,
        z_channels: int,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.ffactor = 2 ** (self.num_resolutions - 1)
        block_in = ch * ch_mult[self.num_resolutions - 1]
        curr_res = resolution // 2 ** (self.num_resolutions - 1)
        self.z_shape = (1, z_channels, curr_res, curr_res)

        self.conv_in = nn.Conv2d(z_channels, block_in, kernel_size=3, stride=1, padding=1)

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in)

        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks + 1):
                block.append(ResnetBlock(in_channels=block_in, out_channels=block_out))
                block_in = block_out
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in)
            self.up.insert(0, up)

        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=block_in, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_in, out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, z: Tensor) -> Tensor:
        """Decode latent tensor ``z`` into reconstructed RGB image space."""
        hidden_states = self.conv_in(z)

        if self.gradient_checkpointing and self.training:
            hidden_states = self._gradient_checkpointing_func(self.mid.block_1.__call__, hidden_states)
            hidden_states = self._gradient_checkpointing_func(self.mid.attn_1.__call__, hidden_states)
            hidden_states = self._gradient_checkpointing_func(self.mid.block_2.__call__, hidden_states)
        else:
            hidden_states = self.mid.block_1(hidden_states)
            hidden_states = self.mid.attn_1(hidden_states)
            hidden_states = self.mid.block_2(hidden_states)

        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                block = self.up[i_level].block[i_block]
                hidden_states = (
                    self._gradient_checkpointing_func(block.__call__, hidden_states)
                    if self.gradient_checkpointing and self.training
                    else block(hidden_states)
                )
                if len(self.up[i_level].attn) > 0:
                    attn = self.up[i_level].attn[i_block]
                    hidden_states = (
                        self._gradient_checkpointing_func(attn.__call__, hidden_states)
                        if self.gradient_checkpointing and self.training
                        else attn(hidden_states)
                    )
            if i_level != 0:
                upsample = self.up[i_level].upsample
                hidden_states = (
                    self._gradient_checkpointing_func(upsample.__call__, hidden_states)
                    if self.gradient_checkpointing and self.training
                    else upsample(hidden_states)
                )

        hidden_states = self.norm_out(hidden_states)
        hidden_states = swish(hidden_states)
        return self.conv_out(hidden_states)


def _posterior_from_cache(
    cache: torch.Tensor,
    *,
    z_channels: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], bool]:
    """Unpack ``(mean, logvar)`` from a cached ``(2, C, H, W)`` or ``(1, 2, C, H, W)`` posterior tensor."""
    if cache.dim() == 5 and int(cache.shape[0]) == 1:
        cache = cache.squeeze(0)
    if cache.dim() == 4 and int(cache.shape[0]) == 2 and int(cache.shape[1]) == z_channels:
        return (cache[0].unsqueeze(0), cache[1].unsqueeze(0)), True
    raise ValueError(
        "BAGEL VAE posterior cache tensor must be shaped (2, C, H, W) "
        f"or singleton-batched (1, 2, C, H, W); got {tuple(cache.shape)}."
    )


__all__ = [
    "BagelVAE",
    "BagelVAEConfig",
    "InferenceMixin",
    "select_bagel_vae_context_items",
]
