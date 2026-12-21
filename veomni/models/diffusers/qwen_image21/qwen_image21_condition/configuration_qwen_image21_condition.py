from pathlib import Path

from transformers.utils import cached_file
from transformers.utils.hub import extract_commit_hash

from veomni.models.configuration_base import VeOmniPretrainedConfig


class QwenImage21ConditionModelConfig(VeOmniPretrainedConfig):
    model_type = "QwenImage21ConditionModel"

    def __init__(
        self,
        base_model_path: str = "",
        processor_subfolder: str = "processor",
        text_encoder_subfolder: str = "text_encoder",
        vae_subfolder: str = "vae",
        height: int | None = None,
        width: int | None = None,
        max_pixels: int = 1_048_576,
        num_train_timesteps: int = 1000,
        enable_edit: bool = False,
        seed: int = 42,
        text_encoder_attn_implementation: str = "sdpa",
        text_encoder_dtype: str = "bfloat16",
        vae_dtype: str = "bfloat16",
        max_sequence_length: int | None = None,
        force_rehash: bool = False,
        **kwargs,
    ):
        if (height is None) != (width is None):
            raise ValueError("Set both Qwen-Image 2.1 height and width, or leave both unset.")
        if height is not None and (height <= 0 or width <= 0 or height % 32 or width % 32):
            raise ValueError("Qwen-Image 2.1 height and width must be positive multiples of 32.")
        if max_pixels < 32 * 32:
            raise ValueError("Qwen-Image 2.1 max_pixels must be at least 1024.")
        if num_train_timesteps < 2:
            raise ValueError("num_train_timesteps must be at least 2.")
        if kwargs.pop("image_resize_mode", "center_crop") != "center_crop":
            raise ValueError("Qwen-Image 2.1 uses DiffSynth center crop. Remove image_resize_mode from the config.")
        if max_sequence_length is not None and max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive or None.")
        for name, dtype in (("text_encoder_dtype", text_encoder_dtype), ("vae_dtype", vae_dtype)):
            if dtype not in ("float32", "bfloat16", "float16"):
                raise ValueError(f"{name} must be float32, bfloat16 or float16.")
        # Accept earlier DiffSynth configs without retaining the removed selector.
        if kwargs.pop("training_recipe", "diffsynth") != "diffsynth":
            raise ValueError("Qwen-Image 2.1 uses the DiffSynth schedule. Remove training_recipe from the config.")
        kwargs.pop("scheduler_subfolder", None)
        self.base_model_path = base_model_path
        self.processor_subfolder = processor_subfolder
        self.text_encoder_subfolder = text_encoder_subfolder
        self.vae_subfolder = vae_subfolder
        self.height = height
        self.width = width
        self.max_pixels = max_pixels
        self.num_train_timesteps = num_train_timesteps
        self.enable_edit = enable_edit
        self.seed = seed
        self.text_encoder_attn_implementation = text_encoder_attn_implementation
        self.text_encoder_dtype = text_encoder_dtype
        self.vae_dtype = vae_dtype
        self.max_sequence_length = max_sequence_length
        self.force_rehash = force_rehash
        super().__init__(**kwargs)

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        config_dict = dict(config_dict)
        for key in (
            "training_recipe",
            "scheduler_subfolder",
            "image_resize_mode",
            "height",
            "width",
            "max_pixels",
            "num_train_timesteps",
            "text_encoder_dtype",
            "vae_dtype",
            "max_sequence_length",
        ):
            if key in kwargs:
                config_dict[key] = kwargs.pop(key)
        return super().from_dict(config_dict, **kwargs)

    @classmethod
    def get_config_dict(cls, pretrained_model_name_or_path, **kwargs):
        hub_options = {
            k: kwargs[k] for k in ("revision", "token", "cache_dir", "local_files_only", "subfolder") if k in kwargs
        }
        probe = dict(
            hub_options, _raise_exceptions_for_missing_entries=False, _raise_exceptions_for_connection_errors=False
        )
        source = Path(pretrained_model_name_or_path)
        config_file = (
            str(source) if source.is_file() else cached_file(pretrained_model_name_or_path, "config.json", **probe)
        )
        marker = config_file
        if marker is None:
            # A pipeline root or a metadata-only condition snapshot can omit the root config.json.
            marker = cached_file(pretrained_model_name_or_path, "model_index.json", **probe)
            if marker is None:
                marker = cached_file(
                    pretrained_model_name_or_path, f"{kwargs.get('vae_subfolder', 'vae')}/config.json", **hub_options
                )
        revision = extract_commit_hash(marker, None)
        if revision:
            hub_options["revision"] = revision
            kwargs["revision"] = revision
        config = {}
        if config_file is not None:
            config, kwargs = super().get_config_dict(pretrained_model_name_or_path, **kwargs)
        config["base_model_path"] = str(source.parent if source.is_file() else pretrained_model_name_or_path)
        prefix = hub_options.pop("subfolder", None)
        if prefix:
            for component in ("processor", "text_encoder", "vae"):
                key = f"{component}_subfolder"
                name = kwargs.pop(key, config.get(key, component))
                config[key] = f"{prefix.rstrip('/')}/{name}"
        config["_component_hub_kwargs"] = hub_options
        return config, kwargs

    def to_dict(self):
        result = super().to_dict()
        result.pop("_component_hub_kwargs", None)
        return result
