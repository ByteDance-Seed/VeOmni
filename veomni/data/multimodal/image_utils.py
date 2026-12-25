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


import io
import math
import os
from io import BytesIO
from typing import Any, ByteString, Dict, List, Union

import numpy as np
import requests
import torch
from PIL import Image


ImageInput = Union[
    Image.Image,
    np.ndarray,
    ByteString,
    str,
    Dict[str, Any],
]


def load_image_bytes_from_path(image_path: str):
    image = Image.open(image_path).convert("RGB")
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="JPEG")
    return image_bytes.getvalue()


def save_image_bytes_to_file(image_bytes, output_path):
    image_bytes = io.BytesIO(image_bytes)
    image = Image.open(image_bytes).convert("RGB")
    image.save(output_path)


def smart_resize(
    image: Image.Image,
    scale_factor: int = None,
    image_min_pixels: int = None,
    image_max_pixels: int = None,
    max_ratio: int = None,
    **kwargs,
):
    width, height = image.size
    if max_ratio is not None:
        ratio = max(width, height) / min(width, height)
        if ratio > max_ratio:
            raise ValueError(f"absolute aspect ratio must be smaller than {max_ratio}, got {ratio}")

    if scale_factor is not None:
        h_bar = max(scale_factor, round(height / scale_factor) * scale_factor)
        w_bar = max(scale_factor, round(width / scale_factor) * scale_factor)
    else:
        h_bar = height
        w_bar = width

    if image_max_pixels is not None and h_bar * w_bar > image_max_pixels:
        beta = math.sqrt((height * width) / image_max_pixels)
        if scale_factor is not None:
            h_bar = math.floor(height / beta / scale_factor) * scale_factor
            w_bar = math.floor(width / beta / scale_factor) * scale_factor
        else:
            h_bar = math.floor(height / beta)
            w_bar = math.floor(width / beta)
    if image_min_pixels is not None and h_bar * w_bar < image_min_pixels:
        beta = math.sqrt(image_min_pixels / (height * width))
        if scale_factor is not None:
            h_bar = math.ceil(height * beta / scale_factor) * scale_factor
            w_bar = math.ceil(width * beta / scale_factor) * scale_factor
        else:
            h_bar = math.ceil(height * beta)
            w_bar = math.ceil(width * beta)
    image = image.resize((w_bar, h_bar))
    return image


def load_image_from_path(image: str, mode: str = "RGB", **kwargs):
    if image.startswith("http://") or image.startswith("https://"):
        response = requests.get(image, timeout=(5, 30))
        # ``raise_for_status`` surfaces a 404 / 5xx with the URL + status code
        # instead of letting PIL raise a downstream ``UnidentifiedImageError``
        # on the HTML error body, which obscures the real failure.
        response.raise_for_status()
        image_obj = Image.open(BytesIO(response.content))
    else:
        if not os.path.exists(image):
            raise FileNotFoundError(f"Image path does not exist: {image}")
        image_obj = Image.open(image)
    with image_obj:
        return image_obj.convert(mode)


def load_image_from_bytes(image: bytes, mode: str = "RGB", **kwargs):
    with Image.open(BytesIO(image)) as decoded:
        return decoded.convert(mode)


def load_image(image: ImageInput, mode: str = "RGB", **kwargs):
    """Load an image into a ``PIL.Image.Image`` in the requested mode (default RGB).

    Accepts ``str`` (path/URL), raw encoded ``bytes``/``bytearray``,
    ``PIL.Image.Image``, or a ``datasets``-style dict: ``path`` first (falling
    back to ``bytes`` when it is an unavailable basename), then ``bytes``, then
    ``image`` for dicts holding only a decoded ``PIL.Image.Image``.
    """
    if isinstance(image, str):
        return load_image_from_path(image, mode=mode, **kwargs)
    elif isinstance(image, (bytes, bytearray)):
        return load_image_from_bytes(image, mode=mode, **kwargs)
    elif isinstance(image, Image.Image):
        return image.convert(mode)
    elif isinstance(image, dict):
        if isinstance(image.get("path"), str) and image["path"]:
            try:
                return load_image_from_path(image["path"], mode=mode, **kwargs)
            except FileNotFoundError:
                # `datasets` stores only a basename in "path" for embedded images.
                if image.get("bytes") is None:
                    raise
        if image.get("bytes") is not None:
            return load_image_from_bytes(image["bytes"], mode=mode, **kwargs)
        if isinstance(image.get("image"), Image.Image):
            return image["image"].convert(mode)
        raise ValueError(f"Unsupported image dict, expected 'path'/'bytes'/'image' keys, got: {sorted(image.keys())}")
    else:
        raise NotImplementedError(f"Unsupported image type: {type(image)}")


def resize_and_center_crop(
    image: Image.Image, height: int, width: int, *, max_resize_pixels: int | None = None
) -> Image.Image:
    """Resize to fill the crop while preserving aspect ratio and color mode."""
    from torchvision.transforms import InterpolationMode, functional

    scale = max(width / image.width, height / image.height)
    size = (round(image.height * scale), round(image.width * scale))
    if max_resize_pixels is not None and math.prod(size) > max_resize_pixels:
        raise ValueError(f"Resize to {size} is too large for the requested {(height, width)} crop.")
    image = functional.resize(image, size, interpolation=InterpolationMode.BILINEAR)
    return functional.center_crop(image, (height, width))


def fetch_images(images: List[ImageInput], **kwargs):
    images = [load_image(image) for image in images]
    max_image_nums = kwargs.get("max_image_nums", len(images))
    images = images[:max_image_nums]
    images = [smart_resize(image, **kwargs) for image in images]
    return images


def save_image_tensors_to_file(image_tensors: torch.Tensor, output_path: str):
    # `.round()` before `.to(torch.uint8)` is load-bearing — uint8 cast TRUNCATES
    # toward zero (so 127.5 → 127, not 128).  Without the explicit round the
    # saved PNG drifts ±1 LSB from the float pixel intensity, which fails
    # bit-exact parity against numpy / PIL reference encoders downstream.
    image_tensors = (image_tensors * 255.0).clamp(0, 255).round()
    image_tensors = image_tensors.cpu().to(torch.uint8).numpy()
    image = Image.fromarray(image_tensors)
    image.save(output_path)
