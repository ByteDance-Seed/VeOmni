"""HF PreTrainedModel wrapper for MiniMaxH3 DiT.

Wraps the raw MiniMaxH3DiT nn.Module (see ..minimax_h3_core.minimax_h3_dit) and
handles:
- HF from_pretrained / _from_config loading
- Forward pass with unpatchify + negation + loss computation
- _no_split_modules for FSDP2

Loss is computed INTERNALLY (model pops training_target from kwargs)
because VeOmni's DiTTrainer does not pop/process training targets externally.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.modeling_outputs import ModelOutput

from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel

from ...minimax_h3_image.layout import pack_image_samples
from ..minimax_h3_core.batch_packing import pack_samples
from ..minimax_h3_core.core import bind_minimax_attention, is_flash_attn_impl
from ..minimax_h3_core.minimax_h3_dit import (
    MiniMaxH3Attention,
    MiniMaxH3DiT,
    MiniMaxH3FP32Linear,
    MiniMaxH3PDDHeads,
    MiniMaxH3StandaloneFP32Linear,
    unpack_audio,
    unpatchify_video,
)
from ..minimax_h3_core.training_objectives import cfg_calibrated_mse
from .configuration_minimax_h3_transformer import MiniMaxH3DiTModelConfig


@dataclass
class MiniMaxH3DiTOutput(ModelOutput):
    """Predictions contain image rows, one video/audio pair, or per-modality lists when packed."""

    loss: dict | None = None
    predictions: list | None = None


_PACKED_FLASH_BACKENDS = (
    "veomni_flash_attention_2",
    "veomni_flash_attention_2_hub",
    "veomni_flash_attention_3",
    "veomni_flash_attention_3_hub",
    "flash_attention_2",
    "flash_attention_2_hub",
    "flash_attention_3",
    "flash_attention_3_hub",
)


def _veomni_attn_impl(attn_implementation: str | None) -> str | None:
    if attn_implementation in (None, "eager", "veomni_eager", "sdpa", "veomni_sdpa"):
        return None
    if attn_implementation.startswith("flash_attention_"):
        return f"veomni_{attn_implementation}"
    if attn_implementation.startswith("veomni_flash_attention_"):
        return attn_implementation
    return None


class MiniMaxH3DiTModel(PreTrainedModel):
    config_class = MiniMaxH3DiTModelConfig
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    # MiniMaxH3DiT is listed so FSDP2 scans its root-level FP32 projections.
    _no_split_modules = ["MiniMaxH3DiTBlock", "MiniMaxH3DiT"]
    _activation_offload_target_classes = ["MiniMaxH3DiTBlock"]
    _checkpoint_conversion_mapping = {"^": "dit."}

    @property
    def dtype(self) -> torch.dtype:
        """Report the backbone dtype to HF, independently of the FP32 projections."""
        return next(self.dit.condition_proj.parameters()).dtype

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # Attention validates and binds its backend on the first forward.
        return attn_implementation

    def get_ignore_modules_in_mixed_precision(self):
        """Shard the official FP32 projections without FSDP parameter casting.

        FSDP2 calls this hook, so it also rejects LoRA on those projections.
        """
        from .....lora.layers import LoraLinear

        for module in self.dit.modules():
            if isinstance(module, LoraLinear) and isinstance(module.base_layer, MiniMaxH3FP32Linear):
                raise NotImplementedError("H3 does not support LoRA on its FP32 projections.")
        return (MiniMaxH3StandaloneFP32Linear, MiniMaxH3PDDHeads)

    def __init__(self, config: MiniMaxH3DiTModelConfig, **kwargs):
        super().__init__(config)
        # HF's marker; each DiT block owns its checkpoint boundary.
        self.gradient_checkpointing = False
        self.dit = MiniMaxH3DiT(
            num_layers=config.num_layers,
            token_refiner_num_layers=config.token_refiner_num_layers,
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            attention_head_dim=config.attention_head_dim,
            ffn_hidden_size=config.ffn_hidden_size,
            latents_dim=config.latents_dim,
            audio_latents_dim=config.audio_latents_dim,
            patch_size=config.patch_size,
            text_dim=config.text_dim,
            timestep_input_dim=config.timestep_input_dim,
            time_embed_hidden_size=config.time_embed_hidden_size,
            time_embed_dim=config.time_embed_dim,
            adaln_out_features=config.adaln_out_features,
            final_adaln_out_features=config.final_adaln_out_features,
            rope_inv_freq_len=config.rope_inv_freq_len,
            norm_eps=config.norm_eps,
            qk_norm_eps=config.qk_norm_eps,
            final_norm_eps=config.final_norm_eps,
            audio_enabled=config.audio_enabled,
            num_pdd_heads=config.num_pdd_heads,
            config=config,
        )

        self._configure_packed_attention(config.ops_config.attn_implementation)
        # Use the same HF initialization and loading lifecycle for CPU and meta construction.
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module):
        # Keep the native initialization recipe. HF guards already-loaded tensors when filling missing keys.
        if isinstance(module, torch.nn.Linear):
            module.reset_parameters()
        else:
            super()._init_weights(module)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, every_n_layers: int = 1) -> None:
        """Enable checkpointing that preserves gradients for keyword block inputs."""
        checkpoint_kwargs = dict(gradient_checkpointing_kwargs or {})
        if checkpoint_kwargs.get("use_reentrant"):
            raise ValueError(
                "MiniMax-H3 does not support reentrant checkpointing with differentiable keyword inputs. "
                "Set model.accelerator.gradient_checkpointing.enable_reentrant=False."
            )
        checkpoint_kwargs["use_reentrant"] = False
        super().gradient_checkpointing_enable(checkpoint_kwargs, every_n_layers=every_n_layers)

    def freeze_model(self) -> None:
        """Freeze the released output heads in the H3-Image training recipe."""
        if self.config.condition_model_type == "MiniMaxH3ImageConditionModel":
            self.dit.final_layer.pdd_out.requires_grad_(False)
            self.dit.final_layer.video_out.requires_grad_(False)

    def _configure_packed_attention(self, attn_implementation):
        """Record the attention backend. Do not bind it yet: FA4/NPU/pre-SM90
        cannot construct ``veomni_flash_attention_4``, so a flash name is
        validated and bound on the first forward.
        """
        self._packed_attn_implementation = attn_implementation

    def _load_packed_attention_kernel(self):
        implementation = self._packed_attn_implementation
        if implementation in (None, "eager", "veomni_eager", "sdpa", "veomni_sdpa"):
            return
        impl = _veomni_attn_impl(implementation)
        if impl is None or implementation not in _PACKED_FLASH_BACKENDS:
            raise ValueError(f"Unsupported H3 packing backend: {implementation}")
        for module in self.dit.modules():
            if isinstance(module, MiniMaxH3Attention):
                bind_minimax_attention(module, is_causal=False, impl=impl)

    def _forward_batch(self, samples):
        self._load_packed_attention_kernel()
        negatives = [sample.get("unconditional_inputs") for sample in samples]
        negative_predictions = [None] * len(samples)
        if any(negative is not None for negative in negatives):
            if any(negative is None for negative in negatives):
                raise ValueError("Packed H3 samples must consistently enable or disable CFG.")
            # Negative first: no graph, same current model, never a frozen/EMA teacher.
            with torch.no_grad():
                negative_output = self._forward_batch(negatives)
            negative_predictions = list(zip(*negative_output.predictions))
        packed_inputs, row_counts = pack_samples(samples)
        video, audio = self.dit(**packed_inputs, packed_batch=True)
        video_parts = video.split([v for v, _ in row_counts])
        audio_parts = audio.split([a for _, a in row_counts])
        outputs = [
            self._finish_outputs(v, a, unconditional_predictions=negative, **sample)
            for sample, v, a, negative in zip(samples, video_parts, audio_parts, negative_predictions)
        ]
        if any((out.loss is None) != (outputs[0].loss is None) for out in outputs):
            raise ValueError("All H3 samples must consistently supply or omit training targets.")
        losses = None
        if outputs[0].loss is not None:
            # Plain sample mean (no-audio samples are already zero-weighted): with the trainer's /K this
            # weights every sample 1/G, as with M=1, regardless of which samples share a microbatch.
            losses = {key: torch.stack([out.loss[key] for out in outputs]).mean() for key in outputs[0].loss}
        # Per-sample lists: samples in one microbatch may differ in video/audio geometry.
        return MiniMaxH3DiTOutput(
            predictions=[[out.predictions[0] for out in outputs], [out.predictions[1] for out in outputs]],
            loss=losses,
        )

    def _forward_image_batch(self, samples):
        for sample in samples:
            self._validate_image_inputs(sample)
            num_pdd_heads = sample["num_pdd_heads"]
            if num_pdd_heads is not None and num_pdd_heads != self.config.num_pdd_heads:
                raise ValueError("Condition schedule and transformer must have the same number of PDD heads.")
            if any(sample[key] is None for key in ("training_target", "pdd_step_index", "image_loss_weight")):
                raise ValueError("Packed H3-Image SFT requires targets, PDD step indices and loss weights.")
        packed_inputs, row_counts = pack_image_samples(samples)
        self._load_packed_attention_kernel()
        video, _ = self.dit(**packed_inputs, packed_batch=True)
        outputs = [
            self._finish_outputs(rows, None, **sample) for rows, sample in zip(video.split(row_counts), samples)
        ]
        return MiniMaxH3DiTOutput(
            predictions=[output.predictions[0] for output in outputs],
            loss={"mse_image": torch.stack([output.loss["mse_image"] for output in outputs]).mean()},
        )

    @staticmethod
    def _validate_image_inputs(sample):
        allowed = {
            "x",
            "img_position_ids",
            "unique_timesteps",
            "inverse_indices",
            "update_mask",
            "token_tags",
            "prompt_embeds",
            "img_pos_info",
            "text_pos_info",
            "img_pos_for_infer_output_info",
            "packed_seq_params",
            "refiner_packed_seq_params",
            "training_target",
            "pdd_step_index",
            "num_pdd_heads",
            "image_loss_weight",
            "skip_mask_out_condition",
            "cond_rows",
        }
        forbidden = {
            "audio_x",
            "audio_pos_info",
            "audio_latent_shape",
            "training_target_audio",
            "video_latent_shape",
            "scheduler_audio",
            "scheduler_video",
            "unconditional_inputs",
        }
        if any(sample.get(key) is not None for key in forbidden) or any(
            key not in allowed and key not in forbidden for key in sample
        ):
            raise ValueError("Audio-free H3 expects visual rows without audio/video training metadata.")

    def forward(
        self,
        x=None,
        audio_x=None,
        img_position_ids=None,
        unique_timesteps=None,
        inverse_indices=None,
        update_mask=None,
        token_tags=None,
        prompt_embeds=None,
        img_pos_info=None,
        audio_pos_info=None,
        text_pos_info=None,
        img_pos_for_infer_output_info=None,
        packed_seq_params=None,
        refiner_packed_seq_params=None,
        training_target=None,
        training_target_audio=None,
        video_latent_shape=None,
        audio_latent_shape=None,
        timestep_indices=None,
        position_ids=None,
        image_indices=None,
        text_indices=None,
        pdd_step_index=None,
        *,
        num_pdd_heads=None,
        image_loss_weight=None,
        **kwargs,
    ) -> MiniMaxH3DiTOutput | torch.Tensor:
        """Run the shared H3 backbone for image and audio/video inputs.

        Image inference passes ``position_ids`` and returns raw velocity rows.
        Condition-model inputs pass ``img_position_ids`` and return predictions
        with the training sign and an optional MSE loss.

        video_latent_shape: (T_v, latent_h//2, latent_w//2) for unpatchify_video
        audio_latent_shape: (audio_channel, T_a) for unpack_audio
        """
        if isinstance(x, list):
            if not x:
                raise ValueError("H3 requires a nonempty microbatch.")
            columns = dict(
                x=x,
                audio_x=audio_x,
                img_position_ids=img_position_ids,
                unique_timesteps=unique_timesteps,
                inverse_indices=inverse_indices,
                update_mask=update_mask,
                token_tags=token_tags,
                prompt_embeds=prompt_embeds,
                img_pos_info=img_pos_info,
                audio_pos_info=audio_pos_info,
                text_pos_info=text_pos_info,
                img_pos_for_infer_output_info=img_pos_for_infer_output_info,
                packed_seq_params=packed_seq_params,
                refiner_packed_seq_params=refiner_packed_seq_params,
                training_target=training_target,
                training_target_audio=training_target_audio,
                video_latent_shape=video_latent_shape,
                audio_latent_shape=audio_latent_shape,
                pdd_step_index=pdd_step_index,
                num_pdd_heads=num_pdd_heads,
                image_loss_weight=image_loss_weight,
                **kwargs,
            )
            for key, value in (
                ("timestep_indices", timestep_indices),
                ("position_ids", position_ids),
                ("image_indices", image_indices),
                ("text_indices", text_indices),
            ):
                if value is not None:
                    columns[key] = value
            for key, values in columns.items():
                if isinstance(values, list) and len(values) != len(x):
                    raise ValueError(f"H3 input column {key} has length {len(values)}, expected {len(x)}.")
            samples = [
                {key: value[i] if isinstance(value, list) else value for key, value in columns.items()}
                for i in range(len(x))
            ]
            if len(samples) == 1:
                return self.forward(**samples[0])
            if not self.config.audio_enabled:
                return self._forward_image_batch(samples)
            return self._forward_batch(samples)

        image_inference = not self.config.audio_enabled and position_ids is not None
        if image_inference:
            x = x.squeeze(0) if x.dim() == 3 else x
            prompt_embeds = prompt_embeds.squeeze(0) if prompt_embeds.dim() == 3 else prompt_embeds
            inverse_indices = timestep_indices
            img_position_ids = position_ids.unsqueeze(0)
            img_pos_info = {"position_ids": image_indices}
            text_pos_info = {"position_ids": text_indices}
            img_pos_for_infer_output_info = img_pos_info

        skip_mask_out_condition = kwargs.pop("skip_mask_out_condition", False)
        cond_rows = kwargs.pop("cond_rows", 0)
        audio_cond_rows = kwargs.pop("audio_cond_rows", 0)
        scheduler_video = kwargs.pop("scheduler_video", None)
        scheduler_audio = kwargs.pop("scheduler_audio", None)
        negative_inputs = kwargs.pop("unconditional_inputs", None)
        if num_pdd_heads is not None and num_pdd_heads != self.config.num_pdd_heads:
            raise ValueError("Condition schedule and transformer must have the same number of PDD heads.")
        if not self.config.audio_enabled:
            self._validate_image_inputs(
                dict(
                    audio_x=audio_x,
                    audio_pos_info=audio_pos_info,
                    audio_latent_shape=audio_latent_shape,
                    training_target_audio=training_target_audio,
                    video_latent_shape=video_latent_shape,
                    scheduler_audio=scheduler_audio,
                    scheduler_video=scheduler_video,
                    unconditional_inputs=negative_inputs,
                    **kwargs,
                )
            )
            if training_target is not None and (pdd_step_index is None or image_loss_weight is None):
                raise ValueError("H3-Image SFT requires a PDD step index and a loss weight.")
            skip_mask_out_condition = skip_mask_out_condition or update_mask is None
        negative_predictions = None
        if negative_inputs is not None:
            with torch.no_grad():
                negative_predictions = self.forward(**negative_inputs).predictions

        if not self.config.audio_enabled or is_flash_attn_impl(self._packed_attn_implementation or ""):
            self._load_packed_attention_kernel()
        video_tokens, audio_tokens = self.dit(
            x=x,
            audio_x=audio_x,
            img_position_ids=img_position_ids,
            unique_timesteps=unique_timesteps,
            inverse_indices=inverse_indices,
            update_mask=None if skip_mask_out_condition else update_mask,
            token_tags=token_tags,
            prompt_embeds=prompt_embeds,
            img_pos_info=img_pos_info,
            audio_pos_info=audio_pos_info,
            text_pos_info=text_pos_info,
            img_pos_for_infer_output_info=img_pos_for_infer_output_info,
            packed_seq_params=packed_seq_params,
            refiner_packed_seq_params=refiner_packed_seq_params,
            skip_mask_out_condition=skip_mask_out_condition,
            pdd_step_index=pdd_step_index,
        )

        if image_inference:
            return video_tokens
        return self._finish_outputs(
            video_tokens,
            audio_tokens,
            cond_rows=cond_rows,
            audio_cond_rows=audio_cond_rows,
            video_latent_shape=video_latent_shape,
            audio_latent_shape=audio_latent_shape,
            training_target=training_target,
            training_target_audio=training_target_audio,
            scheduler_video=scheduler_video,
            scheduler_audio=scheduler_audio,
            unconditional_predictions=negative_predictions,
            image_loss_weight=image_loss_weight,
            **kwargs,
        )

    @staticmethod
    def _finish_outputs(
        video_tokens,
        audio_tokens,
        *,
        cond_rows=0,
        audio_cond_rows=0,
        video_latent_shape=None,
        audio_latent_shape=None,
        training_target=None,
        training_target_audio=None,
        scheduler_video=None,
        scheduler_audio=None,
        has_audio=True,
        unconditional_predictions=None,
        training_cfg_scales=(1.0, 1.0),
        training_cfg_curvature_power=2.0,
        image_loss_weight=None,
        **kwargs,
    ):
        """Remove reference rows, unpack target predictions, and compute target-only losses."""
        # Slice off condition rows (v_video_rows[cond_rows_count:])
        if cond_rows > 0:
            video_tokens = video_tokens[cond_rows:]
        if audio_cond_rows > 0:
            audio_tokens = audio_tokens[audio_cond_rows:]

        if audio_tokens is None:
            prediction = -video_tokens
            loss = None
            if training_target is not None:
                loss = {"mse_image": cfg_calibrated_mse(prediction, training_target) * image_loss_weight}
            return MiniMaxH3DiTOutput(loss=loss, predictions=[prediction])

        # Unpatchify per-token output → dense latent tensors.
        # unpatchify_video expects patchify_video's input shape (full latent
        # T/H/W: f, h, w = video_latents.shape[2:]);
        # packed stores the halved H/W (latent_h_patched), so double back.
        T_v, hp, wp = video_latent_shape
        video_logits = unpatchify_video(video_tokens, T_v, hp * 2, wp * 2)

        C, Ta = audio_latent_shape
        audio_logits = unpack_audio(audio_tokens, C, Ta)

        # Negate: model_fn returns -v, matching training_target = noise - clean
        video_pred = -video_logits
        audio_pred = -audio_logits

        loss = None
        if training_target is not None and training_target_audio is not None:
            negatives = unconditional_predictions if unconditional_predictions is not None else (None, None)
            loss_video = cfg_calibrated_mse(
                video_pred,
                training_target,
                unconditional=negatives[0],
                scale=training_cfg_scales[0],
                curvature_power=training_cfg_curvature_power,
            )
            loss_audio = cfg_calibrated_mse(
                audio_pred,
                training_target_audio,
                unconditional=negatives[1],
                scale=training_cfg_scales[1],
                curvature_power=training_cfg_curvature_power,
            )

            # Apply timestep-dependent training weights
            # t_video / t_audio passed directly from process_condition (t = 1 - sigma)
            t_video_val = kwargs.pop("t_video", None)
            t_audio_val = kwargs.pop("t_audio", None)

            if scheduler_video is not None and t_video_val is not None:
                sigma_v = 1.0 - float(t_video_val)
                # Host scalar: the scheduler looks the weight up on its own (CPU) timesteps.
                ts_v = torch.tensor(sigma_v * scheduler_video.num_train_timesteps)
                weight_v = scheduler_video.training_weight(ts_v)
                loss_video = loss_video * weight_v

            if scheduler_audio is not None and t_audio_val is not None:
                sigma_a = 1.0 - float(t_audio_val)
                ts_a = torch.tensor(sigma_a * scheduler_audio.num_train_timesteps)
                weight_a = scheduler_audio.training_weight(ts_a)
                loss_audio = loss_audio * weight_a

            if has_audio is False:
                # Silent placeholder audio is not a target; keep the graph but drop the supervision.
                loss_audio = loss_audio * 0.0
            loss = {"mse_video": loss_video, "mse_audio": loss_audio}

        return MiniMaxH3DiTOutput(
            loss=loss,
            predictions=[video_pred, audio_pred],
        )
