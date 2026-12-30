"""MAGI-2 base configuration (sand-ai/MAGI-2, revision b2622a9)."""

from dataclasses import asdict, dataclass, field

from veomni.models.configuration_base import VeOmniPretrainedConfig
from veomni.ops import OpsSelection, VeomniOp


def sink_attention(implementation: str) -> VeomniOp:
    """Resolve the requested backend before allocating the expert banks."""
    if implementation in ("eager", "veomni_eager"):
        return VeomniOp("attention", "bidirectional_sink", "eager")
    if implementation in ("flash_attention_2", "veomni_flash_attention_2"):
        return VeomniOp("attention", "bidirectional_sink", "torch_npu")
    raise ValueError("MAGI-2 requires eager attention or flash_attention_2 on Ascend with native sink gradients.")


@dataclass
class Magi2MoEConfig:
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    num_heads: int = 16
    moe_layers: list[int] = field(default_factory=lambda: list(range(2, 38)))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    split_merge_intermediate_size: int = 8192

    def __post_init__(self):
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("top_k must be between 1 and num_experts per MoE head.")
        if self.num_heads < 1 or self.split_merge_intermediate_size % self.num_heads:
            raise ValueError("MoE heads must evenly divide split_merge_intermediate_size.")


class Magi2Config(VeOmniPretrainedConfig):
    """Parameters of the 482B DiT. Load the untagged base config with Magi2Config.from_pretrained."""

    model_type = "magi2"

    def __init__(
        self,
        num_layers: int = 40,
        hidden_size: int = 6144,
        head_dim: int = 128,
        num_heads_q: int = 64,
        num_heads_kv: int = 8,
        video_in_channels: int = 48,
        audio_in_channels: int = 64,
        text_in_channels: int = 5120,
        intermediate_size: int = 16384,
        mm_layers: list[int] | None = None,
        use_multimodal_rope: bool = True,
        mhc_config: dict | None = None,
        moe_config: dict | Magi2MoEConfig | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads_q = num_heads_q
        self.num_heads_kv = num_heads_kv
        self.video_in_channels = video_in_channels
        self.audio_in_channels = audio_in_channels
        self.text_in_channels = text_in_channels
        self.intermediate_size = intermediate_size
        self.mm_layers = [0, 1, 38, 39] if mm_layers is None else mm_layers
        self.use_multimodal_rope = use_multimodal_rope
        self.mhc_config = {"num_stream": 4} if mhc_config is None else mhc_config
        self.moe_config = (
            moe_config if isinstance(moe_config, Magi2MoEConfig) else Magi2MoEConfig(**(moe_config or {}))
        )

        if num_heads_q < 1 or num_heads_kv < 1 or num_heads_q % num_heads_kv:
            raise ValueError("Query heads must be a positive multiple of key/value heads.")
        bands = hidden_size // num_heads_q // 8
        if not bands or bands * (8 if use_multimodal_rope else 6) > head_dim:
            raise ValueError("The Fourier rotary dimensions must fit inside head_dim.")
        if self.mhc_config["num_stream"] < 1 or num_layers < 1:
            raise ValueError("MAGI-2 requires at least one residual stream and one layer.")
        if any(i not in range(num_layers) for i in self.mm_layers + self.moe_config.moe_layers):
            raise ValueError("mm_layers and moe_layers must index the configured layers.")

    def to_dict(self):
        return {**super().to_dict(), "moe_config": asdict(self.moe_config)}

    def validate_build_prerequisites(self) -> None:
        """Reject unsupported kernel selections before allocating the expert banks."""
        from veomni.distributed.parallel_state import get_parallel_state

        state = get_parallel_state()
        if state.sp_enabled or state.ep_enabled:
            raise NotImplementedError("MAGI-2 requires a complete sequence and local experts on each rank.")
        sink_attention(self.ops_config.attn_implementation)
        for op in ("linear", "gated_mlp", "moe", "mhc", "rotary_pos_emb"):
            name = f"{op}_implementation"
            choices = OpsSelection.from_config_value(getattr(self.ops_config, name)).all_impls()
            if any(choice not in (None, "eager") for choice in choices):
                raise ValueError(f"MAGI-2 only supports eager {name}, got {choices}.")
