"""RGBA loading and DiffSynth image geometry for Qwen-Image 2.1."""

import math
from io import BytesIO

import PIL.Image
import requests


def load_qwen_image21_rgba(image):
    """Load Qwen-Image 2.1 images without discarding their alpha channel."""
    if isinstance(image, str):
        if image.startswith(("http://", "https://")):
            response = requests.get(image, timeout=(5, 30))
            response.raise_for_status()
            image = BytesIO(response.content)
        with PIL.Image.open(image) as loaded:
            return loaded.convert("RGBA")
    if isinstance(image, bytes):
        with PIL.Image.open(BytesIO(image)) as loaded:
            return loaded.convert("RGBA")
    raise NotImplementedError


def resize_qwen_image21_training_image(
    image: PIL.Image.Image, *, height: int | None = None, width: int | None = None, max_pixels: int = 1048576
) -> PIL.Image.Image:
    """Apply the DiffSynth training dataset's RGBA resize and center crop."""
    import torchvision.transforms.functional as TF

    if image.mode != "RGBA":
        image = image.convert("RGBA")
    original_width, original_height = image.size
    if height is None or width is None:
        height, width = original_height, original_width
        if height * width > max_pixels:
            scale = (height * width / max_pixels) ** 0.5
            height, width = int(height / scale), int(width / scale)
        height = height // 32 * 32
        width = width // 32 * 32
        if not height or not width:
            raise ValueError("Image is too small after DiffSynth's 32-pixel rounding. Set a fixed height and width.")

    scale = max(width / original_width, height / original_height)
    resize_size = (round(original_height * scale), round(original_width * scale))
    # Avoid allocating a multi-GiB RGBA intermediate just to discard it in the crop.
    if math.prod(resize_size) > max(64 * 1024**2, height * width):
        raise ValueError(
            f"Qwen-Image 2.1 resize to {resize_size} is too large for the requested {(height, width)} crop."
        )
    image = TF.resize(
        image,
        resize_size,
        interpolation=TF.InterpolationMode.BILINEAR,
    )
    return TF.center_crop(image, (height, width))


def resize_qwen_image21_reference_image(
    image: PIL.Image.Image, *, target_size: tuple[int, int], min_pixels: int | None
) -> PIL.Image.Image:
    """Apply the DiffSynth edit unit's second resize to a crop-processed reference."""
    target_width, target_height = target_size
    ratio = image.width / image.height
    width = math.sqrt(target_width * target_height * ratio)
    height = width / ratio
    width = round(width / 32) * 32
    height = round(height / 32) * 32
    if not width or not height:
        raise ValueError(
            "Reference is too narrow after DiffSynth's 32-pixel rounding. Increase the target resolution."
        )
    if min_pixels is not None and width * height < min_pixels:
        scale = math.sqrt(min_pixels / (width * height))
        width = math.ceil(width * scale / 32) * 32
        height = math.ceil(height * scale / 32) * 32
    return image.resize((width, height), resample=PIL.Image.Resampling.LANCZOS)
