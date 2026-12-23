"""Qwen-Image 2.1 training geometry and interleaved Qwen3-VL prompts."""

import math

import torch
from PIL import Image
from transformers import Qwen3VLProcessor

from veomni.data.multimodal.image_utils import resize_and_center_crop

from .configuration_qwen_image21_condition import QwenImage21ConditionModelConfig


_MAX_TEXT_POSITIONS = 8192
_SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
_PROMPT_TAIL = "<|im_end|>\n<|im_start|>assistant\n"
_PROMPT_TEMPLATE = (
    f"<|im_start|>system\n{_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{{references}}{{prompt}}{_PROMPT_TAIL}"
)


def as_list(value, length=None):
    if value is None:
        return [None] * length if length is not None else []
    return value if isinstance(value, list) else [value]


def resize_qwen_image21_training_image(
    image: Image.Image, *, height: int | None = None, width: int | None = None, max_pixels: int = 1048576
) -> Image.Image:
    """Apply the DiffSynth training dataset's RGBA resize and center crop."""
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    if height is None or width is None:
        height, width = image.height, image.width
        if height * width > max_pixels:
            scale = (height * width / max_pixels) ** 0.5
            height, width = int(height / scale), int(width / scale)
        height = height // 32 * 32
        width = width // 32 * 32
        if not height or not width:
            raise ValueError("Image is too small after DiffSynth's 32-pixel rounding. Set a fixed height and width.")

    # Limit the intermediate for extreme aspect ratios before allocating it.
    return resize_and_center_crop(image, height, width, max_resize_pixels=max(64 * 1024**2, height * width))


def resize_qwen_image21_reference_image(
    image: Image.Image, *, target_size: tuple[int, int], min_pixels: int | None
) -> Image.Image:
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
    return image.resize((width, height), resample=Image.Resampling.LANCZOS)


class QwenImage21ConditionProcessor:
    """Prepare RGBA VAE inputs and RGB prompt references from the same crop."""

    def __init__(self, config: QwenImage21ConditionModelConfig, processor: Qwen3VLProcessor):
        self.config = config
        self.processor = processor
        system_message = [{"role": "system", "content": [{"type": "text", "text": _SYSTEM_PROMPT}]}]
        system_tokens = self.processor.apply_chat_template(system_message, tokenize=True, return_dict=False)
        self._system_tokens = len(
            system_tokens if not system_tokens or isinstance(system_tokens[0], int) else system_tokens[0]
        )
        self._image_token_id = self.processor.tokenizer.encode("<|image_pad|>")[0]

    def prepare_samples(self, inputs, outputs, images):
        for prompt, references, target in self._split_image_inputs(inputs, outputs, images):
            target = self.prepare_image(target)
            yield prompt, [self.prepare_image(image, target_size=target.size) for image in references], target

    def _split_image_inputs(self, inputs, outputs, images):
        samples = as_list(inputs)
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
            sample_images = as_list(sample_images)
            if len(sample_images) != count + 1:
                raise ValueError("Images must follow reference placeholders, then the target placeholder.")
            result.append((texts[0], sample_images[:-1], sample_images[-1]))
        return result

    def prepare_image(self, image, *, target_size=None):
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

    def prepare_prompt(self, prompt, references, reference_shapes):
        """Build Qwen3-VL inputs and the positions retained for the DiT."""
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
        return model_inputs, positions, image_mask
