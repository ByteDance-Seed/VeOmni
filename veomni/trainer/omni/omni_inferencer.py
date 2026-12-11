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

"""OmniInferencer — SeedOmni inference driver.

Standalone from :class:`OmniTrainer`, and like it holds exactly one model
handle: ``self.model``.  Which of the two SeedOmni build paths produces it
depends on whether any module opts into a distributed build via its YAML
``accelerator.fsdp_config`` block (see ``infer_*.yaml`` ``modules:``
overrides deep-merged into the launcher base):

* all-``eager`` (the inference default) — no VeOmni infrastructure is needed, so
  the handle is a plain composed ``PreTrainedModel`` from
  :meth:`OmniModel.from_pretrained`, with standard ``PreTrainedModel``
  sub-modules placed by ``device_map``.
* any FSDP2 / DDP / ExtraParallel module — the handle is an
  :class:`~veomni.models.seed_omni.omni_model_runtime.OmniModelRuntime`
  composing one :class:`OmniModuleRuntime` per module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist

from ...arguments.omni_arguments_types import (
    OmniArguments,
    OmniModuleRuntimeArguments,
    build_omni_model_runtime_args,
)
from ...models.seed_omni.modeling_omni import OmniModel
from ...models.seed_omni.omni_model_runtime import OmniModelRuntime, build_omni_model_runtime
from ...models.seed_omni.processing_omni import OmniProcessor
from ...models.seed_omni.utils.graph_profiler import GraphProfiler
from ...utils import helper
from .omni_trainer import OmniTrainer, batch_to_device


logger = helper.create_logger(__name__)


def _module_needs_distributed(module_args: OmniModuleRuntimeArguments) -> bool:
    """True when a module opts into a distributed build (FSDP2 / ExtraParallel / DDP).

    A module needs an initialised process group + its own :class:`ParallelState`
    whenever it is **not** a single-process ``eager`` load — i.e. ``fsdp2``
    (incl. expert-parallel ``ep`` / vocab-parallel ``emb``) or ``ddp`` (a replicated backbone alongside
    the sharded modules). ``eager`` is the inference default
    (``build_omni_module_runtime_args``) and loads via ``device_map`` without collectives.
    """
    fsdp_mode = module_args.accelerator.fsdp_config.fsdp_mode
    return bool(fsdp_mode and str(fsdp_mode).lower() not in ("eager",))


@dataclass
class InferenceRequest:
    """A single inference call."""

    prompt: str
    images: list[Any] = field(default_factory=list)
    audios: list[Any] = field(default_factory=list)
    videos: list[Any] = field(default_factory=list)
    # Decode knobs forwarded to the media fetchers (``fps`` / ``max_frames`` /
    # ``use_audio_in_video`` / …). A clip with sound is one entry in ``videos``
    # plus ``use_audio_in_video``, never a video paired with an entry in
    # ``audios`` — see :meth:`OmniProcessor.__call__`.
    mm_configs: dict[str, Any] = field(default_factory=dict)
    generation_kwargs: dict[str, Any] = field(default_factory=dict)


class OmniInferencer:
    """SeedOmni inference driver over a single model handle."""

    model: OmniModel | OmniModelRuntime
    processor: OmniProcessor

    def __init__(self, args: OmniArguments):
        self.args = args

        self.omni_model_runtime = build_omni_model_runtime_args(args, for_inference=True)
        # Read after the build: an HF ``model_path`` sets ``seed_omni_model_path`` to its weight-free view.
        self.checkpoint_root = self.omni_model_runtime.resolved_model_path

        self._distributed = any(
            _module_needs_distributed(self.omni_model_runtime.modules[name])
            for name in self.omni_model_runtime.module_names
        )
        if self._distributed:
            self.device = OmniTrainer._setup(args, save_launch_args=False)
        helper.set_seed(args.infer.seed, args.infer.enable_full_determinism)
        if args.infer.enable_full_determinism:
            logger.info_rank0(
                "OmniInferencer: full determinism is ON "
                "(NCCL_DETERMINISTIC / cuDNN disabled). "
                "Pass --infer.enable_full_determinism false for serving speed."
            )
        self._build_model()

        # Nest artefacts under <output_dir>/<infer_type>/ (infer_type is resolved
        # during build_omni_model_runtime_args(for_inference=True) when left unset).
        infer_type = args.model.launcher_config("infer_type")
        args.infer.output_dir = os.path.join(args.infer.output_dir, infer_type)
        logger.info_rank0(f"OmniInferencer: model_path = {self.checkpoint_root}")
        logger.info_rank0(f"OmniInferencer: scenario = {infer_type}")
        logger.info_rank0(f"OmniInferencer: output_dir = {args.infer.output_dir}")

    @property
    def modules(self) -> dict[str, torch.nn.Module]:
        return self.model.modules_dict

    def _build_model(self) -> None:
        """Build ``self.model`` — bare HF :class:`OmniModel` or :class:`OmniModelRuntime`.

        With every module on ``fsdp_mode: eager`` there are no collectives and no
        per-module meta-init to orchestrate, so the graph runs on a plain
        composed ``PreTrainedModel`` loaded straight from the split checkpoint —
        the same object a non-VeOmni user gets from
        :meth:`OmniModel.from_pretrained`.  The launcher's
        :class:`OmniModelRuntimeArguments` is projected onto an :class:`OmniConfig` here
        so ``model.model_config.modules`` overrides (graphs, per-module
        ``model_config``) still apply.

        As soon as one module needs FSDP2 / DDP / ExtraParallel, every module is
        built by its own :class:`OmniModuleRuntime` under its own
        :class:`ParallelState` and the handle becomes the VeOmni runtime.
        """
        self.module_names = self.omni_model_runtime.module_names
        if self._distributed:
            self.model = build_omni_model_runtime(
                self.omni_model_runtime,
                for_inference=True,
            )
        else:
            config = self.omni_model_runtime.to_hf_config()
            config.load_checkpoint_sidecars(self.checkpoint_root)
            torch_dtype = self.args.model.launcher_config("torch_dtype")
            if torch_dtype is None:
                torch_dtype = self.args.model.launcher_config("dtype", "auto")
            if isinstance(torch_dtype, str) and torch_dtype != "auto":
                resolved_dtype = getattr(torch, torch_dtype, None)
                if not isinstance(resolved_dtype, torch.dtype):
                    raise ValueError(f"Unsupported torch_dtype={torch_dtype!r} in model_config.")
                torch_dtype = resolved_dtype
            device_map = self.args.model.launcher_config("device_map", "auto")
            if device_map is None:
                device_map = "auto"
            self.model = OmniModel.from_pretrained(
                self.checkpoint_root,
                config=config,
                torch_dtype=torch_dtype,
                device_map=device_map,
            ).eval()
            logger.info_rank0(
                f"OmniInferencer: eager load of {len(self.module_names)} module(s) ({self.module_names}) "
                f"from {self.checkpoint_root}."
            )
        self.processor = OmniProcessor.from_config(self.model.config, checkpoint_root=self.checkpoint_root)
        self.model_config = self.model.config

    def _runtime_generation_kwargs(self) -> dict[str, Any]:
        """Return per-request generation kwargs with the resolved scenario attached."""
        infer_args = self.args.infer
        generation_kwargs = dict(infer_args.generation_kwargs)
        requested_infer_type = generation_kwargs.get("infer_type")
        active_infer_type = self.args.model.launcher_config("infer_type")
        if requested_infer_type is not None and requested_infer_type != active_infer_type:
            raise ValueError(
                "`infer.generation_kwargs.infer_type` conflicts with `model.model_config.infer_type`: "
                f"{requested_infer_type!r} != {active_infer_type!r}."
            )
        generation_kwargs["infer_type"] = active_infer_type
        return generation_kwargs

    def generate(self) -> dict[str, Any]:
        """Run one inference request end-to-end (FSM + save outputs)."""
        infer_args = self.args.infer
        assert infer_args.prompt, "--infer.prompt is required (use a non-empty string)."
        request = InferenceRequest(
            prompt=infer_args.prompt,
            images=list(infer_args.images),
            audios=list(infer_args.audios),
            videos=list(infer_args.videos),
            mm_configs=dict(infer_args.mm_configs),
            generation_kwargs=self._runtime_generation_kwargs(),
        )
        ctx = self._run(request)
        self.finalize(ctx, output_dir=infer_args.output_dir)
        return ctx

    def finalize(
        self,
        ctx: dict[str, Any],
        *,
        output_dir: str,
    ) -> None:
        """Persist the reply, the FSM trace and any generated media from one ``generate`` call.

        Under a distributed launch every rank runs the FSM (the collectives need
        all ranks) and — with replicated/greedy decoding — produces the same
        output, so only rank 0 writes the outputs to disk.
        """
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        os.makedirs(output_dir, exist_ok=True)

        reply = _extract_generated_text(ctx["generated"])
        reply_path = os.path.join(output_dir, "reply.txt")
        with open(reply_path, "w", encoding="utf-8") as f:
            f.write(reply + ("\n" if reply and not reply.endswith("\n") else ""))
        logger.info_rank0(f"finalize: reply ({len(reply)} chars) → {reply_path}")
        if reply:
            logger.info_rank0(f"--- reply ---\n{reply}\n-------------")

        # Before the media: decoding a waveform or an image can fail, and the
        # trace is what you would reach for to find out why the FSM got there.
        profiler = ctx.get("profiler")
        trace = profiler.save_records() if isinstance(profiler, GraphProfiler) else []
        trace_path = os.path.join(output_dir, "trace.txt")
        with open(trace_path, "w", encoding="utf-8") as f:
            f.write("\n".join(trace) + "\n")
        logger.info_rank0(f"finalize: FSM trace ({len(trace)} lines) → {trace_path}")

        written = _save_generated_media(ctx["generated"], output_dir)

        if not reply and not written:
            logger.warning_rank0("finalize: FSM produced no reply and no media.")

    def _begin_graph_trace(self) -> GraphProfiler | None:
        """Open a per-request FSM trace on the VeOmni runtime handle.

        Inference always traces (there is no train-step window to gate on). The
        bare-HF handle has no profiler hook — :meth:`finalize` then writes an
        empty trace.
        """
        if isinstance(self.model, OmniModelRuntime):
            return self.model.begin_request_trace(self.args.train.graph_profile)
        return None

    def _run(self, req: InferenceRequest) -> dict[str, Any]:
        request_dict = self.processor(
            text=req.prompt,
            images=req.images or None,
            audios=req.audios or None,
            videos=req.videos or None,
            mm_configs=req.mm_configs or None,
            inference=True,
            **req.generation_kwargs,
        )
        if self._distributed:
            # Every module sits on this rank's device, as in training. An eager
            # ``device_map="auto"`` load may spread modules across devices, so
            # there each module's ``pre_generate`` places its own inputs.
            request_dict = batch_to_device(request_dict, self.device)
        self.model.reset()
        profiler = self._begin_graph_trace()
        with torch.no_grad():
            generated = self.model.generate(request_dict, generation_kwargs=req.generation_kwargs)
        return {"generated": generated, "profiler": profiler}


def _generated_items(generated: list[dict[str, Any]], item_type: str) -> list[dict[str, Any]]:
    """The emitted items of one modality that actually carry a value.

    A graph can append a typed row and leave it unfilled — a talker round that
    produced no speech, for instance — and such a row must not become a file.
    """
    return [
        item
        for item in generated
        if isinstance(item, dict) and item.get("type") == item_type and item.get("value") is not None
    ]


def _save_generated_media(generated: list[dict[str, Any]], output_dir: str) -> dict[str, int]:
    """Write the non-text modalities one ``generate`` call produced, a file per item.

    Split out of :meth:`OmniInferencer.finalize` because this is the only part
    of inference that has to know how each modality is encoded on disk; keeping
    it here leaves ``finalize`` a readable list of what gets persisted.

    Each item goes to its modality's saver in ``MEDIA_SAVERS`` together with its
    whole ``meta``; which facts a modality needs (an audio rate, a clip's fps and
    sound rate) is the saver's business, not this loop's. Those facts come from
    the item rather than a default here because only the emitting module knows
    them — the audio tower, the codec and the talker do not even share a rate. A
    clip with sound is one ``video`` item and one muxed file, not an ``.mp4``
    plus a stray ``.wav``.

    The data-layer import sits in the body to keep the boundary legible: this
    function is the only place the trainer reaches into ``data/`` for IO.

    Returns the number of files written per modality, omitting modalities that
    produced none, so the caller can distinguish "generated nothing" from
    "generated something".
    """
    from ...data.seed_omni.utils.media import MEDIA_SAVERS

    written: dict[str, int] = {}
    for item_type, saver in MEDIA_SAVERS.items():
        items = _generated_items(generated, item_type)
        for idx, item in enumerate(items):
            out_path = os.path.join(output_dir, f"generated_{item_type}_{idx}{saver.suffix}")
            saver.save(out_path, item["value"], item.get("meta"))
            logger.info_rank0(f"finalize: {item_type} #{idx} → {out_path}")
        if items:
            written[item_type] = len(items)
    return written


def _extract_generated_text(generated: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in generated:
        if not isinstance(item, dict) or item.get("type") != "text":
            continue
        value = item.get("value")
        if value is None:
            continue
        text = str(value)
        if text:
            parts.append(text)
    return "\n".join(parts)


__all__ = [
    "OmniInferencer",
    "InferenceRequest",
]
