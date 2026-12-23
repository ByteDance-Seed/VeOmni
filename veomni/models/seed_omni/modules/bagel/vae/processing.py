"""Image processor + worker-side preprocessor for BAGEL VAE.

:class:`BagelVAEPreprocessor` is the picklable, weight-free CPU worker
counterpart (see :class:`~veomni.models.seed_omni.modules.module_processing_base.ModulePreprocessorBase`) —
built straight off the checkpoint dir, with no model instance involved. Like
:mod:`..siglip_navit.processing`, BAGEL ships no separate
``preprocessor_config.json``: the image processor is derived from the
module's own ``config.json`` via :meth:`BagelVAEProcessor.from_config`.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TVF
from transformers.image_processing_utils import BaseImageProcessor, BatchFeature

from ....utils.conversation import _IMG_TAG_KEY, _OMNI_TOKEN_LEN, ConversationItem, iter_desired_items
from ...module_processing_base import ModulePreprocessorBase
from ..sources import BAGEL_CONTEXT_KEY, BAGEL_SIGLIP_CONTEXT, BAGEL_VAE_CONTEXT, bagel_context
from .configuration import BagelVAEConfig


_VALID_IMG_TAGS = frozenset({"und", "gen", "edit"})


class BagelVAEProcessor(BaseImageProcessor):
    """BAGEL VAE image processor.

    Owns raw-image resize and normalization for VAE encode. Carrier selection,
    context tagging, and latent scatter stay in the module mixin.
    """

    model_input_names = ["pixel_values"]

    def __init__(
        self,
        image_stride: int = 16,
        max_image_size: int = 1024,
        min_image_size: int = 512,
        max_pixels: int = 14 * 14 * 9 * 1024,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.image_stride = image_stride
        self.max_image_size = max_image_size
        self.min_image_size = min_image_size
        self.max_pixels = max_pixels
        self.image_mean = [0.5, 0.5, 0.5] if image_mean is None else image_mean
        self.image_std = [0.5, 0.5, 0.5] if image_std is None else image_std

    @classmethod
    def from_config(cls, config: Any) -> BagelVAEProcessor:
        return cls(
            image_stride=int(config.image_stride),
            max_image_size=int(config.max_image_size),
            min_image_size=int(config.min_image_size),
            max_pixels=int(config.max_pixels),
            image_mean=list(config.image_mean),
            image_std=list(config.image_std),
        )

    def preprocess(
        self,
        images: Any,
        *,
        return_tensors: str | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        **kwargs: Any,
    ) -> BatchFeature:
        """Resize, normalize, and batch-pad ``images`` into ``pixel_values`` and ``pixel_shapes``."""
        del return_tensors, kwargs
        image_list = images if isinstance(images, list) else [images]
        pixel_values = [
            _preprocess_image(
                image,
                image_stride=self.image_stride,
                max_image_size=self.max_image_size,
                min_image_size=self.min_image_size,
                max_pixels=self.max_pixels,
                image_mean=self.image_mean,
                image_std=self.image_std,
            )
            for image in image_list
        ]
        pixel_shapes = torch.tensor(
            [[int(pixel.shape[-2]), int(pixel.shape[-1])] for pixel in pixel_values],
            dtype=torch.long,
        )
        pixel_values = torch.stack(_pad_to_batch_size(pixel_values), dim=0)

        if dtype is not None:
            pixel_values = pixel_values.to(dtype=dtype)
        if device is not None:
            pixel_values = pixel_values.to(device=device)
            pixel_shapes = pixel_shapes.to(device=device)
        return BatchFeature(data={"pixel_values": pixel_values, "pixel_shapes": pixel_shapes})

    def postprocess(self, images: torch.Tensor | list[torch.Tensor], **kwargs: Any) -> list[Image.Image]:
        """Convert decoded VAE image tensors in ``[-1, 1]`` back to RGB PIL images."""
        del kwargs
        image_list = images if isinstance(images, list) else [images]
        out: list[Image.Image] = []
        for image in image_list:
            if image.dim() == 4:
                out.extend(_decoded_tensor_to_pil(item) for item in image)
            else:
                out.append(_decoded_tensor_to_pil(image))
        return out


def _preprocess_image(
    image: Any,
    *,
    image_stride: int,
    max_image_size: int,
    min_image_size: int,
    max_pixels: int,
    image_mean: list[float],
    image_std: list[float],
) -> torch.Tensor:
    """Resize and normalize ``image`` into a stride-aligned ``[3, H, W]`` float32 tensor."""
    if isinstance(image, (Image.Image, np.ndarray)):
        pil_image = _to_rgb_pil(image if isinstance(image, Image.Image) else Image.fromarray(image))
        pil_image = _resize_pil(
            pil_image,
            image_stride=image_stride,
            max_image_size=max_image_size,
            min_image_size=min_image_size,
            max_pixels=max_pixels,
        )
        tensor = _pil_to_rgb_tensor(pil_image)
    else:
        tensor = _to_rgb_tensor(image)
        tensor = _resize_tensor(
            tensor,
            image_stride=image_stride,
            max_image_size=max_image_size,
            min_image_size=min_image_size,
            max_pixels=max_pixels,
        )
    mean = torch.tensor(image_mean, dtype=torch.float32, device=tensor.device).view(-1, 1, 1)
    std = torch.tensor(image_std, dtype=torch.float32, device=tensor.device).view(-1, 1, 1)
    return tensor.sub(mean).div(std)


def _to_rgb_tensor(image: Any) -> torch.Tensor:
    """Convert a PIL image, NumPy array, or tensor into a ``[3, H, W]`` RGB tensor in ``[0, 1]``."""
    if isinstance(image, Image.Image):
        pil_image = _to_rgb_pil(image)
        array = np.array(pil_image, copy=True)
        return torch.from_numpy(array).permute(2, 0, 1).contiguous().to(dtype=torch.float32).div_(255.0)
    if isinstance(image, np.ndarray):
        return _to_rgb_tensor(Image.fromarray(image))
    if torch.is_tensor(image):
        tensor = image.detach().to(dtype=torch.float32)
        if tensor.dim() != 3:
            raise TypeError(f"BAGEL VAE image tensor must be 3-D, got shape {tuple(tensor.shape)}.")
        if tensor.shape[0] in (1, 3, 4):
            pass
        elif tensor.shape[-1] in (1, 3, 4):
            tensor = tensor.permute(2, 0, 1).contiguous()
        else:
            raise TypeError(f"Unable to infer channel dimension for BAGEL VAE image tensor {tuple(tensor.shape)}.")
        if tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)
        elif tensor.shape[0] == 4:
            alpha = tensor[3:4]
            if alpha.max() > 1:
                alpha = alpha / 255.0
            rgb = tensor[:3]
            if rgb.max() > 1:
                rgb = rgb / 255.0
            tensor = rgb * alpha + (1.0 - alpha)
        if tensor.max() > 1:
            tensor = tensor / 255.0
        return tensor[:3].clamp(0.0, 1.0)
    raise TypeError(f"BAGEL VAE image item value must be PIL, numpy, or tensor, got {type(image).__name__}.")


def _resize_tensor(
    tensor: torch.Tensor,
    *,
    image_stride: int,
    max_image_size: int,
    min_image_size: int,
    max_pixels: int,
) -> torch.Tensor:
    """Resize a ``[3, H, W]`` image tensor with bicubic interpolation to stride-aligned bounds."""
    height, width = tensor.shape[-2:]
    new_width, new_height = _target_size(
        width,
        height,
        image_stride=image_stride,
        max_image_size=max_image_size,
        min_image_size=min_image_size,
        max_pixels=max_pixels,
    )
    if new_width == width and new_height == height:
        return tensor
    resized = F.interpolate(
        tensor.unsqueeze(0),
        size=(new_height, new_width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    return resized.squeeze(0).clamp(0.0, 1.0)


def _resize_pil(
    image: Image.Image,
    *,
    image_stride: int,
    max_image_size: int,
    min_image_size: int,
    max_pixels: int,
    img_num: int = 1,
) -> Image.Image:
    """Resize a PIL image with bicubic interpolation to stride-aligned bounds."""
    width, height = image.size
    new_width, new_height = _target_size(
        width,
        height,
        image_stride=image_stride,
        max_image_size=max_image_size,
        min_image_size=min_image_size,
        max_pixels=max_pixels,
    )
    if new_width == width and new_height == height:
        return image
    return TVF.resize(
        image,
        (new_height, new_width),
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )


def _pad_to_batch_size(images: list[torch.Tensor]) -> list[torch.Tensor]:
    """Zero-pad variable-size ``[C, H, W]`` image tensors on the bottom/right to a common canvas."""
    if not images:
        return images
    max_height = max(int(image.shape[-2]) for image in images)
    max_width = max(int(image.shape[-1]) for image in images)
    padded = []
    for image in images:
        pad_height = max_height - int(image.shape[-2])
        pad_width = max_width - int(image.shape[-1])
        if pad_height or pad_width:
            image = F.pad(image, (0, pad_width, 0, pad_height), value=0.0)
        padded.append(image)
    return padded


def unpad_vae_item_pixel_values(item: ConversationItem) -> torch.Tensor:
    """Return ``item.value`` cropped to its ``BAGEL_VAE_PIXEL_SHAPE`` if present."""
    pixel_values = item.value
    if not torch.is_tensor(pixel_values):
        raise TypeError("BAGEL VAE item value must be a tensor.")
    if pixel_values.dim() == 4 and int(pixel_values.shape[0]) == 1:
        pixel_values = pixel_values.squeeze(0)
    if pixel_values.dim() != 3:
        raise ValueError(f"BAGEL VAE expects rank-3 [C, H, W] image tensor, got {tuple(pixel_values.shape)}.")
    pixel_shape = item.meta.get(BAGEL_VAE_PIXEL_SHAPE)
    if torch.is_tensor(pixel_shape):
        dims = pixel_shape.detach().reshape(-1).tolist()
        if len(dims) != 2:
            raise ValueError("BAGEL VAE pixel shape metadata must contain [height, width].")
        height, width = int(dims[0]), int(dims[1])
        pixel_values = pixel_values[..., :height, :width]
    return pixel_values


def crop_latent_to_image_shape(
    latent: torch.Tensor,
    pixel_shape: torch.Tensor | None,
    *,
    downsample: int,
) -> torch.Tensor:
    """Crop spatial batch padding off ``latent`` using the pre-pad ``pixel_shape`` metadata."""
    if not torch.is_tensor(pixel_shape):
        return latent

    shape = pixel_shape.detach().reshape(-1).to(device="cpu", dtype=torch.long)
    if int(shape.numel()) != 2:
        raise ValueError("BAGEL VAE pixel shape metadata must contain [height, width].")

    downsample = max(int(downsample), 1)
    latent_height = int(shape[0].item()) // downsample
    latent_width = int(shape[1].item()) // downsample
    if latent_height <= 0 or latent_width <= 0:
        raise ValueError(
            "BAGEL VAE pixel shape metadata produces an empty latent crop: "
            f"pixel_shape={tuple(int(v.item()) for v in shape)}, downsample={downsample}."
        )
    if latent_height > int(latent.shape[-2]) or latent_width > int(latent.shape[-1]):
        raise ValueError(
            "BAGEL VAE latent crop exceeds encoded latent shape: "
            f"crop=({latent_height}, {latent_width}), latent_shape={tuple(latent.shape)}."
        )
    return latent[..., :latent_height, :latent_width]


def _target_size(
    width: int,
    height: int,
    *,
    image_stride: int,
    max_image_size: int,
    min_image_size: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Compute stride-aligned ``(new_width, new_height)`` within pixel and side-length bounds."""
    scale = min(max_image_size / max(width, height), 1.0)
    scale = max(scale, min_image_size / min(width, height))
    new_width, new_height = _apply_scale(width, height, scale, image_stride)
    if new_width * new_height > max_pixels:
        scale = max_pixels / (new_width * new_height)
        new_width, new_height = _apply_scale(new_width, new_height, scale, image_stride)
    if max(new_width, new_height) > max_image_size:
        scale = max_image_size / max(new_width, new_height)
        new_width, new_height = _apply_scale(new_width, new_height, scale, image_stride)
    return new_width, new_height


def _to_rgb_pil(image: Image.Image) -> Image.Image:
    """Convert ``image`` to RGB, compositing transparency over a white background."""
    if image.mode == "RGBA" or image.info.get("transparency", None) is not None:
        rgba = image.convert("RGBA")
        white = Image.new(mode="RGB", size=rgba.size, color=(255, 255, 255))
        white.paste(rgba, mask=rgba.split()[3])
        return white
    return image.convert("RGB")


def _pil_to_rgb_tensor(image: Image.Image) -> torch.Tensor:
    array = np.array(image, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous().to(dtype=torch.float32).div_(255.0)


def _apply_scale(width: int, height: int, scale: float, stride: int) -> tuple[int, int]:
    new_width = round(width * scale)
    new_height = round(height * scale)
    return (
        max(stride, int(round(new_width / stride) * stride)),
        max(stride, int(round(new_height / stride) * stride)),
    )


def _decoded_tensor_to_pil(image: torch.Tensor) -> Image.Image:
    """Convert a single decoded ``[-1, 1]`` tensor into an RGB ``PIL.Image``."""
    if image.dim() == 4 and image.shape[0] == 1:
        image = image.squeeze(0)
    if image.dim() != 3:
        raise ValueError(f"BAGEL VAE generated image must be rank 3, got shape {tuple(image.shape)}.")
    image = (image.detach().to(dtype=torch.float32).clamp(-1.0, 1.0) * 0.5 + 0.5).clamp(0.0, 1.0)
    if image.shape[0] in (1, 3, 4):
        image = image[:3].permute(1, 2, 0)
    elif image.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Unable to infer channel dimension for BAGEL VAE image tensor {tuple(image.shape)}.")
    image = (image[..., :3] * 255.0).round().to(dtype=torch.uint8).cpu().numpy()
    return Image.fromarray(image)


def copy_image_item(item: ConversationItem) -> ConversationItem:
    """Deep-copy an image ``ConversationItem`` so VAE and SigLIP context copies do not alias."""
    value = item.value
    if torch.is_tensor(value):
        value = value.clone()
    elif isinstance(value, Image.Image):
        value = value.copy()
    else:
        value = copy.deepcopy(value)
    return ConversationItem(
        type=item.type,
        value=value,
        role=item.role,
        is_dummy=item.is_dummy,
        meta=copy.deepcopy(item.meta),
    )


def route_image_contexts(
    conversation_list: list[list[ConversationItem]],
    *,
    inference: bool,
    infer_type: object,
) -> None:
    """Expand raw images into their SigLIP and/or VAE context copies (``BAGEL_CONTEXT_KEY``)."""
    for sample in conversation_list:
        routed: list[ConversationItem] = []
        for item in sample:
            if item.type != "image" or item.is_dummy:
                routed.append(item)
                continue

            if bagel_context(item) in {BAGEL_SIGLIP_CONTEXT, BAGEL_VAE_CONTEXT}:
                routed.append(item)
                continue

            # Interactive inference has no dataset preprocessor, so raw user
            # request images use ``infer_type`` in generation_kwargs for routing.
            if inference and item.role == "user":
                if infer_type == "infer_edit":
                    vae_item = copy_image_item(item)
                    vae_item.meta[BAGEL_CONTEXT_KEY] = BAGEL_VAE_CONTEXT
                    item.meta[BAGEL_CONTEXT_KEY] = BAGEL_SIGLIP_CONTEXT
                    routed.extend([vae_item, item])
                else:
                    item.meta[BAGEL_CONTEXT_KEY] = BAGEL_SIGLIP_CONTEXT
                    routed.append(item)
                continue

            # Training data declares each raw image's role via ``_img_tag``.
            tag = item.meta.get(_IMG_TAG_KEY)
            if tag is None or tag not in _VALID_IMG_TAGS:
                raise ValueError(f"BAGEL route_image_contexts received image with invalid {_IMG_TAG_KEY}: {tag!r}.")
            if tag == "und":
                item.meta[BAGEL_CONTEXT_KEY] = BAGEL_SIGLIP_CONTEXT
                routed.append(item)
            elif tag == "gen":
                item.meta[BAGEL_CONTEXT_KEY] = BAGEL_VAE_CONTEXT
                routed.append(item)
            else:
                # tag == "edit": the same physical image is both VAE context and
                # SigLIP context. Preserve the infer_edit ordering (VAE before
                # SigLIP) so downstream marker wrapping stays stable.
                vae_item = copy_image_item(item)
                vae_item.meta[BAGEL_CONTEXT_KEY] = BAGEL_VAE_CONTEXT
                item.meta[BAGEL_CONTEXT_KEY] = BAGEL_SIGLIP_CONTEXT
                routed.extend([vae_item, item])

        sample[:] = routed


BAGEL_VAE_PIXEL_SHAPE = "bagel_vae_pixel_shape"
# Set by ``offline_encode``: the item already holds its cached posterior, not pixels.
BAGEL_VAE_POSTERIOR = "bagel_vae_posterior"


class BagelVAEPreprocessor(ModulePreprocessorBase):
    """Worker-side image normalize for BAGEL VAE context/target images."""

    def __init__(
        self,
        image_processor: Any,
        dtype: torch.dtype | None = None,
        dummy_pixel_values: torch.Tensor | None = None,
        dummy_pixel_shape: torch.Tensor | None = None,
    ) -> None:
        self._image_processor = image_processor
        self._dtype = dtype
        self._dummy_pixel_values = dummy_pixel_values
        self._dummy_pixel_shape = dummy_pixel_shape

    @classmethod
    def from_pretrained(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BagelVAEPreprocessor:
        """Build straight from the checkpoint dir — no model instance needed.

        BAGEL ships no standalone ``preprocessor_config.json``; the image
        processor is derived from the module's own ``config.json``, with
        ``config_overrides`` (the module's YAML ``model_config:`` block) on top.
        """
        del kwargs
        # ``model_config=`` (not ``**kwargs``): HF drops kwargs the class does not declare.
        config = BagelVAEConfig.from_pretrained(module_path, model_config=config_overrides)
        return cls(BagelVAEProcessor.from_config(config))

    def bind_dummy_inputs(self, config: BagelVAEConfig, dtype: torch.dtype | None = None) -> None:
        """Training-only FSDP-anchor dummy — pure ``(config, dtype)``, no live model."""
        size = max(int(config.image_stride), int(config.downsample) * 2)
        self._dtype = dtype
        self._dummy_pixel_values = torch.zeros(int(config.in_channels), size, size, dtype=dtype)
        self._dummy_pixel_shape = torch.tensor([size, size], dtype=torch.long)

    def preprocess_conversations(
        self,
        conversation_list: list[list[ConversationItem]],
        *,
        inference: bool = False,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Route image contexts, normalize VAE pixel tensors, and append per-sample dummy anchors."""
        del kwargs
        infer_type = None if generation_kwargs is None else generation_kwargs.get("infer_type")
        route_image_contexts(conversation_list, inference=inference, infer_type=infer_type)

        image_items: list[ConversationItem] = []
        missing_samples: list[list[ConversationItem]] = []
        for sample in conversation_list:
            sample_image_items = list(
                iter_desired_items([sample], types=["image"], meta={BAGEL_CONTEXT_KEY: [BAGEL_VAE_CONTEXT]})
            )
            if sample_image_items:
                for item in sample_image_items:
                    if item.meta.get(BAGEL_VAE_POSTERIOR) and _OMNI_TOKEN_LEN not in item.meta:
                        pixel_shape = item.meta.get(BAGEL_VAE_PIXEL_SHAPE)
                        stride = max(int(getattr(self._image_processor, "image_stride", 16)), 1)
                        if torch.is_tensor(pixel_shape) and int(pixel_shape.numel()) == 2:
                            dims = pixel_shape.detach().reshape(-1).tolist()
                            item.meta[_OMNI_TOKEN_LEN] = (int(dims[0]) // stride) * (int(dims[1]) // stride)
                image_items.extend(
                    item for item in sample_image_items if not item.is_dummy and not item.meta.get(BAGEL_VAE_POSTERIOR)
                )
            elif not inference:
                missing_samples.append(sample)

        stride = max(int(getattr(self._image_processor, "image_stride", 16)), 1)
        if image_items:
            inputs = self._image_processor(
                images=[item.value for item in image_items], return_tensors="pt", dtype=self._dtype
            )
            for item, pixels, pixel_shape in zip(
                image_items, inputs["pixel_values"], inputs["pixel_shapes"], strict=True
            ):
                dims = pixel_shape.detach().reshape(-1).tolist()
                height, width = int(dims[0]), int(dims[1])
                item.value = pixels[..., :height, :width].contiguous().to(dtype=self._dtype)
                item.meta[BAGEL_CONTEXT_KEY] = BAGEL_VAE_CONTEXT
                item.meta[BAGEL_VAE_PIXEL_SHAPE] = pixel_shape.to(dtype=torch.long)
                item.meta[_OMNI_TOKEN_LEN] = max(1, (height // stride) * (width // stride))

        if not missing_samples:
            return

        if image_items:
            # VAE encode stacks every context item in the micro-batch, so dummies must
            # match a real processed image shape whenever the batch has one.
            reference_item = image_items[0]
            dummy_pixel_values = torch.zeros_like(reference_item.value, dtype=self._dtype)
            dummy_pixel_shape = reference_item.meta[BAGEL_VAE_PIXEL_SHAPE].to(dtype=torch.long)
        else:
            if self._dummy_pixel_values is None:
                raise RuntimeError(
                    f"{type(self).__name__}: dummy inputs not bound — call bind_dummy_inputs() "
                    "before training use (pure inference never reaches this branch)."
                )
            dummy_pixel_values = self._dummy_pixel_values.to(dtype=self._dtype)
            dummy_pixel_shape = self._dummy_pixel_shape.to(dtype=torch.long)

        dummy_dims = dummy_pixel_shape.detach().reshape(-1).tolist()
        dummy_token_len = max(1, (int(dummy_dims[0]) // stride) * (int(dummy_dims[1]) // stride))

        # The placeholder stands in for a generation target, the primary VAE row.
        for sample in missing_samples:
            sample.append(
                ConversationItem(
                    type="image",
                    value=dummy_pixel_values.clone(),
                    role="assistant",
                    is_dummy=True,
                    meta={
                        _IMG_TAG_KEY: "gen",
                        BAGEL_CONTEXT_KEY: BAGEL_VAE_CONTEXT,
                        BAGEL_VAE_PIXEL_SHAPE: dummy_pixel_shape.clone(),
                        _OMNI_TOKEN_LEN: dummy_token_len,
                    },
                )
            )


__all__ = [
    "BagelVAEProcessor",
    "BagelVAEPreprocessor",
    "copy_image_item",
    "crop_latent_to_image_shape",
    "route_image_contexts",
    "unpad_vae_item_pixel_values",
]
