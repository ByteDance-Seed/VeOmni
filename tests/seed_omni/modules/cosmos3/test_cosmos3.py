"""Cosmos3-Nano on SeedOmni: checkpoint names, the optional action module, the graph against the
monolithic formula, packing, the loss reduction, the CPU preprocessors and the JSONL adapter."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.seed_omni.utils.action_meta import (
    ACTION_FPS_KEY,
    ACTION_MODE_KEY,
    ACTION_WINDOW_FRAMES_KEY,
    DOMAIN_ID_KEY,
    FORWARD_DYNAMICS_ACTION_MODE,
    INVERSE_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
    WAM_ACTION_MODE,
)
from veomni.data.seed_omni.utils.media_metadata import VIDEO_METADATA_KEY, VideoMetadata
from veomni.models.seed_omni import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.cosmos3.action.configuration import Cosmos3ActionConfig
from veomni.models.seed_omni.modules.cosmos3.core import (
    MotRope,
    add_time_conditioning,
    build_action_position_ids,
    build_latent_grid,
    build_latent_position_ids,
    build_packed_layout,
    build_segmented_latent_position_ids,
    build_segmented_text_position_ids,
    flow_matching_loss,
    latent_temporal_positions,
    patchify_latent,
    unpatchify_latent,
)
from veomni.models.seed_omni.modules.cosmos3.core.timestep_embedder import TimestepEmbedder
from veomni.models.seed_omni.modules.cosmos3.flow_connector.configuration import Cosmos3FlowConnectorConfig
from veomni.models.seed_omni.modules.cosmos3.hf_layout import COSMOS3_HF_LAYOUT
from veomni.models.seed_omni.modules.cosmos3.item_meta import FPS_KEY, GEN_LENGTH_KEY, LATENT_KEY, LATENT_SHAPE_KEY
from veomni.models.seed_omni.modules.cosmos3.mot.configuration import Cosmos3MotConfig
from veomni.models.seed_omni.modules.cosmos3.mot.modeling import LAST_LAYER_REASONER_ONLY_KEYS, TRAINABLE_NAME_KEYS
from veomni.models.seed_omni.modules.cosmos3.text_encoder.chat_template import Cosmos3ChatTemplate
from veomni.models.seed_omni.modules.cosmos3.text_encoder.configuration import Cosmos3TextEncoderConfig
from veomni.models.seed_omni.modules.cosmos3.vae.configuration import Cosmos3VaeConfig
from veomni.models.seed_omni.modules.cosmos3.vae.modeling import Cosmos3Vae
from veomni.models.seed_omni.modules.cosmos3.vae.processing import (
    EXTRA_TOKENS_PER_SAMPLE,
    Cosmos3VaePreprocessor,
    prefix_frame_indices,
)
from veomni.models.seed_omni.utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from veomni.utils.device import get_device_id, get_device_type, get_torch_device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

MODULE_TYPES = ("cosmos3_text_encoder", "cosmos3_vae", "cosmos3_mot", "cosmos3_flow_connector", "cosmos3_action")

# The released checkpoint's per-layer and network-level keys, minus the dropped vision / audio ones.
LAYER_KEY_SUFFIXES = frozenset(
    {
        "self_attn.to_q.weight",
        "self_attn.to_k.weight",
        "self_attn.to_v.weight",
        "self_attn.to_out.weight",
        "self_attn.norm_q.weight",
        "self_attn.norm_k.weight",
        "self_attn.add_q_proj.weight",
        "self_attn.add_k_proj.weight",
        "self_attn.add_v_proj.weight",
        "self_attn.to_add_out.weight",
        "self_attn.norm_added_q.weight",
        "self_attn.norm_added_k.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "mlp_moe_gen.gate_proj.weight",
        "mlp_moe_gen.up_proj.weight",
        "mlp_moe_gen.down_proj.weight",
        "input_layernorm.weight",
        "input_layernorm_moe_gen.weight",
        "post_attention_layernorm.weight",
        "post_attention_layernorm_moe_gen.weight",
    }
)
TOP_LEVEL_KEYS = frozenset(
    {
        "embed_tokens.weight",
        "lm_head.weight",
        "norm.weight",
        "norm_moe_gen.weight",
        "proj_in.weight",
        "proj_in.bias",
        "proj_out.weight",
        "proj_out.bias",
        "time_embedder.linear_1.weight",
        "time_embedder.linear_1.bias",
        "time_embedder.linear_2.weight",
        "time_embedder.linear_2.bias",
    }
)
ACTION_KEYS = frozenset(
    {
        "action_modality_embed",
        "action_proj_in.fc.weight",
        "action_proj_in.bias.weight",
        "action_proj_out.fc.weight",
        "action_proj_out.bias.weight",
    }
)

EAGER_OPS = {
    "attn_implementation": "eager",
    "rms_norm_implementation": "eager",
    "rotary_pos_emb_implementation": "eager",
}
TINY_MOT = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 96,
    "mrope_section": (4, 2, 2),
    "unified_3d_mrope_temporal_modality_margin": 15,
}
LATENT_CHANNELS = 2  # patch_latent_dim = 2 * 2 * 2


def _modules(
    attn_implementation: str = "eager", *, with_action: bool = False, **mot_overrides: object
) -> dict[str, torch.nn.Module]:
    torch.manual_seed(0)
    registry = OMNI_MODEL_REGISTRY
    ops = {**EAGER_OPS, "attn_implementation": attn_implementation}
    text_encoder = registry["cosmos3_text_encoder"]()(
        Cosmos3TextEncoderConfig(vocab_size=128, hidden_size=64, generation_marker_ids=[1, 2])
    )
    mot = registry["cosmos3_mot"]()(Cosmos3MotConfig(**{**TINY_MOT, **mot_overrides}, ops_implementation=ops))
    connector = registry["cosmos3_flow_connector"]()(
        Cosmos3FlowConnectorConfig(hidden_size=64, patch_latent_dim=4 * LATENT_CHANNELS, loss_scale=1.0)
    )
    modules = {"cosmos3_text_encoder": text_encoder, "cosmos3_mot": mot, "cosmos3_flow_connector": connector}
    if with_action:
        modules["cosmos3_action"] = registry["cosmos3_action"]()(Cosmos3ActionConfig(hidden_size=64))
    for module in modules.values():
        module.eval()
    # The module builds its chat template from the tokenizer in the setter.
    text_encoder.tokenizer = SimpleNamespace()
    return modules


def _samples() -> list[dict]:
    """Two samples of different prompt length, latent geometry and fps."""
    generator = torch.Generator().manual_seed(1234)
    return [
        {
            "ids": torch.randint(0, 128, (length,), generator=generator),
            "latent": torch.randn(shape, generator=generator),
            "fps": fps,
        }
        for length, shape, fps in (
            (7, (LATENT_CHANNELS, 3, 4, 6), 5.0),
            (3, (LATENT_CHANNELS, 2, 2, 4), None),
        )
    ]


def _conversation(samples: list[dict]) -> list[list[ConversationItem]]:
    """What the CPU preprocessors and the VAE leave on the batch: tokenized prompts and latents."""
    return [
        [
            ConversationItem(type="text", value=sample["ids"].clone(), role="user"),
            ConversationItem(
                type="video",
                value=sample["latent"].clone(),
                role="assistant",
                meta={LATENT_KEY: True, FPS_KEY: sample["fps"]},
            ),
        ]
        for sample in samples
    ]


def _accelerator_device() -> torch.device:
    """The runner's own accelerator, for the device-sensitive cases.

    Those cases carry ``LaunchSpec(device="accelerator")``, so the CI runs them on
    an accelerator while the rest of this file stays CPU-launched.
    """
    device_type = get_device_type()
    if device_type == "cpu":
        pytest.skip("requires an accelerator runtime")
    assert get_torch_device().is_available(), "selected accelerator runtime is unavailable"
    return torch.device(device_type, get_device_id())


def _graph_loss(modules, samples) -> torch.Tensor:
    """Loss through the SeedOmni graph, the VAE step replaced by ready latents."""
    edges = [
        {"from": "cosmos3_text_encoder.encode", "to": "cosmos3_mot"},
        {"from": "cosmos3_flow_connector.embed_latent", "to": "cosmos3_mot"},
        {"from": "cosmos3_mot", "to": "cosmos3_flow_connector.decode_velocity"},
        {"from": "cosmos3_flow_connector.decode_velocity", "to": "end"},
    ]
    config = OmniConfig(
        _module_entries={name: {"model_path": name} for name in modules},
        training_graphs={"default": edges},
        generation_graphs={},
    )
    return OmniModel(config, modules).forward({"conversation_list": _conversation(samples)})["loss"]


def _reference_loss(modules, samples) -> torch.Tensor:
    """The DiT port's monolithic forward, written out over the same parameters and the same draws."""
    text_encoder, mot, connector = (
        modules[name] for name in ("cosmos3_text_encoder", "cosmos3_mot", "cosmos3_flow_connector")
    )
    noisy, targets, masks, timesteps = connector.sample_flow([sample["latent"] for sample in samples])
    patch = connector.patch_size
    und_lengths = [int(sample["ids"].numel()) for sample in samples]
    hidden_und = text_encoder.embed_tokens(torch.cat([sample["ids"] for sample in samples]))
    rows = [patchify_latent(latent, patch) for latent in noisy]
    gen_lengths = [int(row.shape[0]) for row in rows]
    hidden_gen = connector.proj_in(torch.cat(rows))
    row_weight = torch.cat(
        [
            (1.0 - mask.reshape(-1)).repeat_interleave(length // mask.numel()).reshape(-1, 1)
            for mask, length in zip(masks, gen_lengths)
        ]
    )
    sigma = timesteps[0] if len(samples) == 1 else torch.cat(timesteps).repeat_interleave(torch.tensor(gen_lengths))
    hidden_gen = add_time_conditioning(
        hidden_gen, sigma, connector.time_embedder, connector.config.timestep_scale, row_weight=row_weight
    )
    grids = [build_latent_grid(latent.shape, (1, *patch)) for latent in noisy]
    config = mot.config
    und_rope = mot.rotary_emb(build_segmented_text_position_ids(und_lengths))
    gen_rope = mot.rotary_emb(
        build_segmented_latent_position_ids(
            grids,
            fps=[config.base_fps if sample["fps"] is None else sample["fps"] for sample in samples],
            base_fps=config.base_fps,
            temporal_compression_factor=config.temporal_compression_factor,
            enable_fps_modulation=config.enable_fps_modulation,
            temporal_offsets=[length + config.unified_3d_mrope_temporal_modality_margin for length in und_lengths],
        )
    )
    layout = build_packed_layout(und_lengths, gen_lengths) if len(samples) > 1 else None
    for layer in mot.layers:
        hidden_und, hidden_gen = layer(hidden_und, hidden_gen, und_rope=und_rope, gen_rope=gen_rope, layout=layout)
    out = connector.proj_out(mot.norm_moe_gen(hidden_gen))
    losses = [
        flow_matching_loss(
            unpatchify_latent(part, tuple(latent.shape), patch).unsqueeze(0),
            target.unsqueeze(0),
            condition_mask=[mask.unsqueeze(0)],
            loss_scale=connector.config.loss_scale,
        )
        for part, latent, target, mask in zip(out.split(gen_lengths), noisy, targets, masks)
    ]
    return torch.stack(losses).mean()


def test_every_module_is_registered():
    for model_type in MODULE_TYPES:
        for registry in (OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY):
            assert model_type in registry.valid_keys(), (registry, model_type)


@pytest.mark.parametrize("with_action", [False, True])
def test_parameter_names_are_the_checkpoint_keys_of_their_own_module(with_action: bool) -> None:
    """Union equality with the release, and every name routes back to the module that holds it."""
    modules = _modules(with_action=with_action)
    expected = set(TOP_LEVEL_KEYS)
    if with_action:
        expected |= ACTION_KEYS
    for index in range(TINY_MOT["num_hidden_layers"]):
        expected |= {f"layers.{index}.{suffix}" for suffix in LAYER_KEY_SUFFIXES}
    names = set()
    for module_name, module in modules.items():
        for name, _ in module.named_parameters():
            assert COSMOS3_HF_LAYOUT.route(name) == (module_name, name), name
            names.add(name)
    assert names == expected, sorted(names ^ expected)


def test_dropped_and_unknown_checkpoint_keys():
    assert COSMOS3_HF_LAYOUT.route("blocks.0.attn.qkv.weight") is None
    assert COSMOS3_HF_LAYOUT.route("audio_proj_in.weight") is None
    assert COSMOS3_HF_LAYOUT.route("action_pos_embed") is None
    for key in ACTION_KEYS:
        assert COSMOS3_HF_LAYOUT.route(key) == ("cosmos3_action", key)
    with pytest.raises(ValueError, match="no route"):
        COSMOS3_HF_LAYOUT.route("visual.patch_embed.proj.weight")


def test_action_projection_matches_the_release_layout():
    defaults = Cosmos3ActionConfig()
    assert (defaults.hidden_size, defaults.action_dim, defaults.num_embodiment_domains) == (4096, 64, 32)
    action = _modules(with_action=True)["cosmos3_action"]
    assert set(dict(action.named_parameters())) == ACTION_KEYS
    assert all(parameter.requires_grad for parameter in action.parameters())
    hidden = action.config.hidden_size
    domains = action.config.num_embodiment_domains
    action_dim = action.config.action_dim
    assert tuple(action.action_modality_embed.shape) == (hidden,)
    assert tuple(action.action_proj_in.fc.weight.shape) == (domains, hidden * action_dim)
    assert tuple(action.action_proj_in.bias.weight.shape) == (domains, hidden)
    assert tuple(action.action_proj_out.fc.weight.shape) == (domains, action_dim * hidden)
    assert tuple(action.action_proj_out.bias.weight.shape) == (domains, action_dim)
    assert torch.isfinite(action.action_modality_embed).all()


def test_freezing_the_reasoner_keeps_only_the_generation_tower_trainable():
    modules = _modules()
    for module in modules.values():
        if hasattr(module, "freeze_model"):
            module.freeze_model()
    mot = modules["cosmos3_mot"]
    for name, parameter in mot.named_parameters():
        assert parameter.requires_grad == any(key in name for key in TRAINABLE_NAME_KEYS), name
    assert mot.layers[0].self_attn.add_q_proj.weight.requires_grad
    assert mot.norm_moe_gen.weight.requires_grad
    assert not mot.layers[0].self_attn.to_q.weight.requires_grad
    assert not any(p.requires_grad for p in modules["cosmos3_text_encoder"].parameters())
    assert all(parameter.requires_grad for parameter in modules["cosmos3_flow_connector"].parameters())


def test_joint_training_releases_every_parameter_that_reaches_the_loss():
    torch.manual_seed(0)
    mot = OMNI_MODEL_REGISTRY["cosmos3_mot"]()(
        Cosmos3MotConfig(**TINY_MOT, train_joint_reasoner=True, ops_implementation=EAGER_OPS)
    )
    text_encoder = OMNI_MODEL_REGISTRY["cosmos3_text_encoder"]()(
        Cosmos3TextEncoderConfig(vocab_size=128, hidden_size=64, train_joint_reasoner=True)
    )
    mot.freeze_model()
    text_encoder.freeze_model()
    last = f"layers.{TINY_MOT['num_hidden_layers'] - 1}."
    frozen = {name for name, p in mot.named_parameters() if not p.requires_grad}
    expected = {"norm.weight"} | {
        name
        for name, _ in mot.named_parameters()
        if name.startswith(last) and name[len(last) :].startswith(LAST_LAYER_REASONER_ONLY_KEYS)
    }
    assert frozen == expected, sorted(frozen ^ expected)
    assert mot.layers[-1].self_attn.to_k.weight.requires_grad and mot.layers[0].mlp.up_proj.weight.requires_grad
    assert text_encoder.embed_tokens.weight.requires_grad
    assert not text_encoder.lm_head.weight.requires_grad


@pytest.mark.parametrize("count", [1, 2])
def test_every_trainable_parameter_gets_a_gradient(count):
    """What DDP's find_unused_parameters=False needs, in both freeze modes, packed or not."""
    for joint in (False, True):
        modules = _modules(train_joint_reasoner=joint)
        modules["cosmos3_text_encoder"].config.train_joint_reasoner = joint
        for module in modules.values():
            module.train()
            if hasattr(module, "freeze_model"):
                module.freeze_model()
        _graph_loss(modules, _samples()[:count]).backward()
        for module_name, module in modules.items():
            for name, parameter in module.named_parameters():
                assert parameter.requires_grad == (parameter.grad is not None), (joint, module_name, name)


@pytest.mark.parametrize("count", [1, 2])
def test_graph_matches_the_monolithic_forward(count):
    """The four-module split, items and all, computes the DiT port's loss bit for bit."""
    samples = _samples()[:count]
    graph_modules = _modules()
    reference_modules = _modules()
    with torch.no_grad():
        graph = _graph_loss(graph_modules, samples)
        reference = _reference_loss(reference_modules, samples)
    torch.testing.assert_close(graph, reference, rtol=0, atol=0)


@pytest.mark.parametrize("attn_implementation", ["eager", "veomni_eager", "sdpa"])
def test_packed_forward_matches_per_sample_forward(attn_implementation):
    """Packing must isolate samples: each keeps its own positions, fps and attention range."""
    mot = _modules(attn_implementation)["cosmos3_mot"]
    generator = torch.Generator().manual_seed(7)
    und_lengths, grids, fps = [7, 3], [(3, 2, 3), (2, 1, 2)], [5.0, 24.0]
    und = [torch.randn(length, 64, generator=generator) for length in und_lengths]
    gen = [torch.randn(t * h * w, 64, generator=generator) for t, h, w in grids]
    with torch.no_grad():
        packed = mot(torch.cat(und), torch.cat(gen), und_lengths=und_lengths, latent_grids=grids, fps=fps)[
            "hidden_gen"
        ].split([t * h * w for t, h, w in grids])
        for index in range(2):
            alone = mot(
                und[index],
                gen[index],
                und_lengths=und_lengths[index : index + 1],
                latent_grids=grids[index : index + 1],
                fps=fps[index : index + 1],
            )["hidden_gen"]
            torch.testing.assert_close(packed[index], alone, rtol=1e-5, atol=1e-5)


def test_packed_veomni_eager_matches_veomni_sdpa():
    """Packed two-pass Cosmos3 MoT attention matches between ``veomni_eager`` and ``veomni_sdpa``."""
    from veomni.models.seed_omni.modules.cosmos3.core.mot_attention import joint_attention

    eager_mot = _modules("veomni_eager")["cosmos3_mot"]
    sdpa_mot = _modules("veomni_sdpa")["cosmos3_mot"]
    sdpa_mot.load_state_dict(eager_mot.state_dict())

    generator = torch.Generator().manual_seed(11)
    und_lengths, grids, fps = [7, 3], [(3, 2, 3), (2, 1, 2)], [5.0, 24.0]
    gen_lengths = [t * h * w for t, h, w in grids]
    und = torch.cat([torch.randn(length, 64, generator=generator) for length in und_lengths])
    gen = torch.cat([torch.randn(length, 64, generator=generator) for length in gen_lengths])
    with torch.no_grad():
        eager_out = eager_mot(und, gen, und_lengths=und_lengths, latent_grids=grids, fps=fps)
        sdpa_out = sdpa_mot(und, gen, und_lengths=und_lengths, latent_grids=grids, fps=fps)

        layout = build_packed_layout(und_lengths, gen_lengths)
        q_und = torch.randn(sum(und_lengths), 4, 16, generator=generator)
        k_und = torch.randn(sum(und_lengths), 2, 16, generator=generator)
        v_und = torch.randn(sum(und_lengths), 2, 16, generator=generator)
        q_gen = torch.randn(sum(gen_lengths), 4, 16, generator=generator)
        k_gen = torch.randn(sum(gen_lengths), 2, 16, generator=generator)
        v_gen = torch.randn(sum(gen_lengths), 2, 16, generator=generator)
        eager_und, eager_gen = joint_attention(
            eager_mot.layers[0].self_attn, q_und, k_und, v_und, q_gen, k_gen, v_gen, layout=layout
        )
        sdpa_und, sdpa_gen = joint_attention(
            sdpa_mot.layers[0].self_attn, q_und, k_und, v_und, q_gen, k_gen, v_gen, layout=layout
        )

    torch.testing.assert_close(eager_out["hidden_gen"], sdpa_out["hidden_gen"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(eager_und, sdpa_und, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(eager_gen, sdpa_gen, rtol=1e-5, atol=1e-5)


def test_loss_is_a_per_sample_mean():
    """The trainer divides by the micro-batch count, so a micro-batch must not sum its samples."""
    connector = _modules()["cosmos3_flow_connector"]
    shape = (LATENT_CHANNELS, 3, 4, 6)
    rows = torch.randn(3 * 2 * 3, 64)
    target, mask = torch.randn(shape), torch.tensor([1.0, 0.0, 0.0]).view(3, 1, 1)
    single = connector.decode_velocity(rows, [shape], [target], [mask])["_loss"]
    doubled = connector.decode_velocity(torch.cat([rows, rows]), [shape] * 2, [target] * 2, [mask] * 2)["_loss"]
    torch.testing.assert_close(doubled, single)


def test_sampling_stream_resumes_from_its_state():
    connector = _modules()["cosmos3_flow_connector"]
    latents = [sample["latent"] for sample in _samples()]
    state = connector.rng_state_dict()
    first = connector.sample_flow(latents)
    connector.load_rng_state_dict(state)
    again = connector.sample_flow(latents)
    for a, b in zip(first, again):
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def _check_bf16_latents_are_noised_in_fp32(device: torch.device) -> None:
    """With the shipped bf16 VAE, noising in bf16 would round sigma (0.999 -> 1.0) away from the timestep."""
    connector = _modules()["cosmos3_flow_connector"].to(device)
    latents = [sample["latent"].to(device) for sample in _samples()]
    state = connector.rng_state_dict()
    expected = connector.sample_flow([latent.bfloat16().float() for latent in latents])
    connector.load_rng_state_dict(state)
    noisy, targets, masks, timesteps = connector.sample_flow([latent.bfloat16() for latent in latents])
    assert all(x.dtype == torch.float32 for x in noisy + targets)
    assert all(x.device == connector.device for x in noisy + targets)
    for got, want in zip(noisy + targets, expected[0] + expected[1]):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_bf16_latents_are_noised_in_fp32():
    _check_bf16_latents_are_noised_in_fp32(torch.device("cpu"))


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_bf16_latents_are_noised_in_fp32_on_the_accelerator():
    _check_bf16_latents_are_noised_in_fp32(_accelerator_device())


def _check_latent_placement(device: torch.device) -> None:
    """`seedomni_cached` rows are CPU tensors and nothing upstream moves them (see `batch_to_device`)."""
    connector = _modules()["cosmos3_flow_connector"].to(device)
    conversation = _conversation(_samples())
    cached = [item.value for item in conversation[0] if item.type == "video"]
    assert all(latent.device.type == "cpu" for latent in cached)
    latents = connector.embed_latent_pre(conversation_list=conversation)["latents"]
    assert all(latent.device == connector.device for latent in latents)
    # dtype untouched: `sample_flow` owns the fp32 promotion.
    assert all(latent.dtype == original.dtype for latent, original in zip(latents, cached))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_embed_latent_places_cached_latents_on_the_module_device():
    # `cpu` cannot tell a missing move from a no-op, so this case uses `meta`: still a
    # device the cached rows are not on, and available to a CPU-only runner.
    _check_latent_placement(torch.device("meta"))


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_embed_latent_places_cached_latents_on_the_accelerator():
    _check_latent_placement(_accelerator_device())


def test_connector_refuses_lora_adapters():
    from veomni.lora.layers import LoraLinear

    connector = _modules()["cosmos3_flow_connector"]
    connector.proj_in = LoraLinear(connector.proj_in, "default", r=2, lora_alpha=2)
    with pytest.raises(ValueError, match="takes no LoRA adapters"):
        connector.embed_latent([sample["latent"] for sample in _samples()])


def test_gradient_checkpointing_keeps_the_gradients():
    generator = torch.Generator().manual_seed(3)
    und, gen = torch.randn(5, 64, generator=generator), torch.randn(12, 64, generator=generator)
    grads = []
    for checkpointing in (False, True):
        mot = _modules(train_joint_reasoner=True)["cosmos3_mot"]
        mot.freeze_model()
        mot.train()
        if checkpointing:
            mot.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        mot(und, gen, und_lengths=[5], latent_grids=[(2, 2, 3)], fps=[5.0])["hidden_gen"].square().sum().backward()
        grads.append({name: p.grad for name, p in mot.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        torch.testing.assert_close(grads[1][name], grads[0][name], msg=name)


def test_latent_temporal_step_is_base_fps_over_fps():
    """A 5 fps clip at base_fps=24 advances 4.8 per latent frame, not 1.0."""
    positions = latent_temporal_positions(6, fps=5.0)
    assert (positions[1:] - positions[:-1]).tolist() == pytest.approx([4.8] * 5, abs=1e-6)


class _ChatTokenizer:
    """``apply_chat_template`` that emits ``[10, <one id per char>, 11]``."""

    eos_token_id = None
    bos_token_id = None

    def apply_chat_template(self, conversation, **kwargs):
        assert kwargs["add_generation_prompt"] and kwargs["tokenize"]
        return [10, *(100 + ord(char) % 20 for char in conversation[0]["content"]), 11]


def test_chat_template_truncates_then_appends_the_markers():
    template = Cosmos3ChatTemplate(_ChatTokenizer(), generation_marker_ids=[1, 2], max_sequence_length=4)
    sample = [
        ConversationItem(type="text", value="abcdef", role="user"),
        ConversationItem(type="video", value=None, role="assistant"),
    ]
    parts = template.tokenize_conversation(sample)
    prompt = parts[0]
    assert prompt.value.tolist()[:4] == [10, 100 + ord("a") % 20, 100 + ord("b") % 20, 100 + ord("c") % 20]
    assert prompt.value.tolist()[4:] == [1, 2]
    assert (prompt.meta["labels"] == -100).all()
    # Priced before the markers, which the clip's EXTRA_TOKENS_PER_SAMPLE already counts.
    assert prompt.meta[_OMNI_TOKEN_LEN] == 4
    assert parts[1].type == "video"


def test_a_sample_is_priced_like_the_reference_token_counter():
    """und = prompt + 1 (eos), gen = patches + 2 (vision markers): the markers are charged once."""
    template = Cosmos3ChatTemplate(_ChatTokenizer(), generation_marker_ids=[1, 2])
    preprocessor = Cosmos3VaePreprocessor(
        Cosmos3VaeConfig(vae_config={"scale_factor_spatial": 16, "scale_factor_temporal": 4})
    )
    sample = [ConversationItem(type="text", value="abcdef", role="user"), _clip_item(11, 70, 90)]
    template.tokenize(sample)
    preprocessor.preprocess_conversations([sample])
    templated, patches = len("abcdef") + 2, 2 * 2 * 3
    assert EXTRA_TOKENS_PER_SAMPLE == 3
    assert sum(item.meta[_OMNI_TOKEN_LEN] for item in sample) == (templated + 1) + (patches + 2)


def test_text_preprocessor_leaves_cached_prompts_alone():
    from veomni.models.seed_omni.modules.cosmos3.text_encoder.processing import Cosmos3TextEncoderPreprocessor

    template = Cosmos3ChatTemplate(_ChatTokenizer(), generation_marker_ids=[1, 2])
    preprocessor = Cosmos3TextEncoderPreprocessor(template)
    fresh = [ConversationItem(type="text", value="ab", role="user")]
    cached = [ConversationItem(type="text", value=torch.tensor([5, 6]), role="user")]
    preprocessor.preprocess_conversations([fresh, cached])
    assert fresh[0].value.tolist() == [10, 100 + ord("a") % 20, 100 + ord("b") % 20, 11, 1, 2]
    assert cached[0].value.tolist() == [5, 6]


@pytest.mark.parametrize(
    ("total", "video_fps", "indices", "pad"),
    [
        (40, 5.0, list(range(37)), 0),  # 40 frames at the sampling rate: the 4k+1 prefix
        (90, 15.0, list(range(0, 90, 3))[:29], 0),  # 6 s at 15 fps: 30 -> 29 frames, stride 3
        (11, 30.0, [0, 2, 4, 6, 8], 0),  # shorter than min_frames: 5 frames, stride round(11/5)
        (2, 5.0, [0, 1], 3),  # a 2-frame clip pads up to 5
        # Capped at 117, but stride round(1000/117)=9 reaches only 112 frames; the rest pad.
        (1000, 5.0, list(range(0, 1000, 9)), 5),
    ],
)
def test_prefix_frame_indices_match_the_dit_port(total, video_fps, indices, pad):
    """The DiT port's calculate_frame_indices(frame_selection="prefix") with the recipe's settings."""
    assert prefix_frame_indices(total, video_fps, fps=5.0, min_frames=5, max_frames=117, factor=4, remainder=1) == (
        indices,
        pad,
    )


def test_an_action_window_at_the_sample_rate_keeps_every_frame():
    """A 33-frame or 17-frame window stays whole when the container rate is one ulp above 15.

    Dividing by that rate used to land just under the frame count, and the 4k+1 floor
    then dropped 33 frames to 29. A window at a different rate is still resampled.
    """
    container_fps = 15.000000000000002
    for total in (33, 17):
        indices, pad = prefix_frame_indices(
            total, container_fps, fps=15.0, min_frames=5, max_frames=117, factor=4, remainder=1
        )
        assert indices == list(range(total))
        assert pad == 0
    resampled, pad = prefix_frame_indices(33, 30.0, fps=15.0, min_frames=5, max_frames=117, factor=4, remainder=1)
    assert len(resampled) + pad == 13
    resampled, pad = prefix_frame_indices(17, 5.125, fps=5.0, min_frames=5, max_frames=117, factor=4, remainder=1)
    assert len(resampled) + pad == 13


def test_prefix_frame_count_is_calculate_frame_indices():
    try:
        from veomni.data.multimodal import video_utils
    except ImportError:
        pytest.skip("veomni.data.multimodal.video_utils needs PyAV")
    for total in range(1, 400, 7):
        for video_fps in (5.0, 7.5, 15.0, 29.97, 30.0):
            spread, pad = video_utils.calculate_frame_indices(
                total_frames=total,
                video_fps=video_fps,
                fps=5.0,
                frame_factor=4,
                frame_factor_remainder=1,
                min_frames=5,
                max_frames=117,
            )
            indices, prefix_pad = prefix_frame_indices(
                total, video_fps, fps=5.0, min_frames=5, max_frames=117, factor=4, remainder=1
            )
            assert len(indices) + prefix_pad == len(spread) + pad


def _clip_item(frames: int, height: int, width: int, stride: int = 1, fps: float = 30.0) -> ConversationItem:
    video = torch.randint(0, 256, (frames, 3, height, width), dtype=torch.uint8)
    metadata = VideoMetadata(
        fps=fps, total_num_frames=frames * stride, frames_indices=list(range(0, frames * stride, stride))
    )
    return ConversationItem(
        type="video", value=SimpleNamespace(video=video), role="assistant", meta={VIDEO_METADATA_KEY: metadata}
    )


def test_vae_sampling_settings_belong_to_the_processor() -> None:
    config = Cosmos3VaeConfig()
    processor = Cosmos3VaePreprocessor(config)
    assert (processor.sample_fps, processor.min_frames, processor.max_frames) == (5.0, 5, 117)
    assert (processor.frame_factor, processor.frame_factor_remainder) == (4, 1)
    fields = {"sample_fps", "min_frames", "max_frames", "frame_factor", "frame_factor_remainder"}
    assert fields.isdisjoint(config.to_dict())
    with pytest.raises(ValueError, match="frame_factor_remainder"):
        Cosmos3VaePreprocessor(config, frame_factor=4, frame_factor_remainder=4)


@pytest.mark.parametrize("frames", [17, 33])
def test_vae_preserves_fixed_action_windows_only(frames: int) -> None:
    processor = Cosmos3VaePreprocessor(Cosmos3VaeConfig(), sample_fps=15.0, max_frames=117)
    item = _clip_item(frames, 32, 32, fps=15.0)
    item.meta[ACTION_WINDOW_FRAMES_KEY] = frames
    assert processor.select_frames(item)[0].shape[0] == frames
    processor.max_frames = frames - 12
    with pytest.raises(ValueError, match="action window"):
        processor.select_frames(item)
    processor.max_frames = 117
    processor.sample_fps = 5.0
    with pytest.raises(ValueError, match="action window"):
        processor.select_frames(item)
    del item.meta[ACTION_WINDOW_FRAMES_KEY]
    assert processor.select_frames(item)[0].shape[0] < frames


def test_vae_preprocessor_stitches_camera_items_before_selecting_frames():
    """Camera items that carry a stitch place become one clip, then frames are selected.

    The text value is already a token tensor, which is what the chat template
    leaves behind when it runs first. A cached latent is not stitched again.
    """
    pytest.importorskip("av")
    from veomni.data.seed_omni.utils.action_meta import (
        CAMERA_KEY,
        STITCH_COL_KEY,
        STITCH_ROW_KEY,
        STITCH_SIZE_KEY,
    )
    from veomni.data.seed_omni.utils.video import VideoInputs

    preprocessor = Cosmos3VaePreprocessor(
        Cosmos3VaeConfig(vae_config={"scale_factor_spatial": 16, "scale_factor_temporal": 4}), sample_fps=5.0
    )
    left, right = _clip_item(5, 32, 32, fps=5.0), _clip_item(5, 32, 32, fps=5.0)
    left.value.video.fill_(3)
    right.value.video.fill_(9)
    left.value = VideoInputs(video=left.value.video)
    right.value = VideoInputs(video=right.value.video)
    left.meta.update({CAMERA_KEY: "left", STITCH_ROW_KEY: 0, STITCH_COL_KEY: 0, STITCH_SIZE_KEY: [32, 32]})
    right.meta.update({CAMERA_KEY: "right", STITCH_ROW_KEY: 0, STITCH_COL_KEY: 1, STITCH_SIZE_KEY: [32, 32]})
    sample = [
        ConversationItem(type="text", value=torch.tensor([7, 8]), role="user"),
        left,
        right,
        ConversationItem(type="action", value=torch.zeros(2, 4), role="user"),
    ]
    cached_left = ConversationItem(
        type="video",
        value=torch.zeros(4, 1, 2, 2),
        role="user",
        meta={LATENT_KEY: True, CAMERA_KEY: "left", STITCH_ROW_KEY: 0, STITCH_COL_KEY: 0, STITCH_SIZE_KEY: [2, 2]},
    )
    cached_right = ConversationItem(
        type="video",
        value=torch.zeros(4, 1, 2, 2),
        role="user",
        meta={LATENT_KEY: True, CAMERA_KEY: "right", STITCH_ROW_KEY: 0, STITCH_COL_KEY: 1, STITCH_SIZE_KEY: [2, 2]},
    )
    cached = [
        ConversationItem(type="text", value="cached", role="user"),
        cached_left,
        cached_right,
        ConversationItem(type="action", value=torch.zeros(1, 4), role="user"),
    ]
    preprocessor.preprocess_conversations([sample, cached])

    assert [item.type for item in sample] == ["text", "video", "action"]
    assert sample[0].value.tolist() == [7, 8]
    assert STITCH_ROW_KEY not in sample[1].meta
    assert tuple(sample[1].value.shape) == (3, 5, 32, 64)
    assert CAMERA_KEY not in sample[1].meta
    left_pixel = (3 / 255.0) * 2.0 - 1.0
    right_pixel = (9 / 255.0) * 2.0 - 1.0
    assert torch.allclose(sample[1].value[:, :, :, :32], torch.full((3, 5, 32, 32), left_pixel))
    assert torch.allclose(sample[1].value[:, :, :, 32:], torch.full((3, 5, 32, 32), right_pixel))
    assert sample[2].type == "action" and tuple(sample[2].value.shape) == (2, 4)
    assert [item.type for item in cached] == ["text", "video", "video", "action"]
    assert cached[1] is cached_left and cached[2] is cached_right


def test_vae_preprocessor_cuts_resizes_and_prices_the_clip():
    preprocessor = Cosmos3VaePreprocessor(
        Cosmos3VaeConfig(vae_config={"scale_factor_spatial": 16, "scale_factor_temporal": 4})
    )
    long_clip, short_clip = _clip_item(11, 70, 90), _clip_item(2, 64, 64)
    source = long_clip.value.video.clone()
    cached = ConversationItem(type="video", value=torch.zeros(48, 1, 2, 2), role="assistant", meta={LATENT_KEY: True})
    preprocessor.preprocess_conversations([[long_clip], [short_clip], [cached]])

    # 11 frames at 30 fps keep 5, every other one; 70x90 resizes to the 32-grid 64x96.
    assert tuple(long_clip.value.shape) == (3, 5, 64, 96)
    assert long_clip.value.min() >= -1.0 and long_clip.value.max() <= 1.0
    expected = Cosmos3VaePreprocessor.to_vae_input(preprocessor, source[[0, 2, 4, 6, 8]])
    assert torch.equal(long_clip.value, expected)
    # Priced on the frames before the resize: 2 latent frames of ceil(4/2) x ceil(5/2) patches, plus three markers.
    assert long_clip.meta[_OMNI_TOKEN_LEN] == 2 * 2 * 3 + 3
    # The mRoPE spaces latent frames by the kept frames' rate: 30 fps at stride 2 is 15 fps.
    assert long_clip.meta[FPS_KEY] == 15.0
    # 2 frames pad up to 5 by repeating the last one.
    assert short_clip.value.shape[1] == 5
    torch.testing.assert_close(short_clip.value[:, 4], short_clip.value[:, 1])
    assert cached.value.shape == (48, 1, 2, 2) and _OMNI_TOKEN_LEN not in cached.meta


def test_vae_preprocessor_needs_every_source_frame():
    preprocessor = Cosmos3VaePreprocessor(
        Cosmos3VaeConfig(vae_config={"scale_factor_spatial": 16, "scale_factor_temporal": 4})
    )
    with pytest.raises(ValueError, match="mm_configs.fps: null"):
        preprocessor.preprocess_conversations([[_clip_item(11, 64, 64, stride=6)]])


def test_t2v_preprocess():
    from veomni.data.seed_omni.preprocess import cosmos3_t2v_preprocess

    row = {"vision_path": "videos/a.mp4", "t2w_windows": [{"caption_json": {"subjects": ["a bridge"]}}]}
    constructed, media = cosmos3_t2v_preprocess(row, row, data_dir="/data")
    assert constructed == [["user", ("text", '{"subjects": ["a bridge"]}')], ["assistant", ("video", None)]]
    assert media == {"video": [os.path.join("/data", "videos/a.mp4")]}

    dense = {"vision_path": "/abs/a.mp4", "t2w_windows": [{"caption": "a bridge"}]}
    constructed, media = cosmos3_t2v_preprocess(dense, dense, data_dir="/data")
    assert constructed[0][1] == ("text", "a bridge.") and media == {"video": ["/abs/a.mp4"]}
    assert cosmos3_t2v_preprocess(row, row, cfg_dropout_rate=1.0)[0][0][1] == ("text", "")
    assert cosmos3_t2v_preprocess(row, row, cfg_dropout_rate=0.0)[0][0][1][1] != ""

    # A blank structured caption falls back to the dense ones; a URI is not joined to data_dir.
    blank = {
        "vision_path": "https://host/a.mp4",
        "t2w_windows": [{"caption_json": " ", "caption": " "}],
        "caption": "a bridge",
    }
    constructed, media = cosmos3_t2v_preprocess(blank, blank, data_dir="/data")
    assert constructed[0][1] == ("text", "a bridge.") and media == {"video": ["https://host/a.mp4"]}


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("accelerator", marks=pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))),
    ]
)
def precision_device(request):
    return torch.device("cpu") if request.param == "cpu" else _accelerator_device()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_timestep_frequencies_survive_dtype_round_trip(dtype, precision_device):
    reference = TimestepEmbedder(32).to(device=precision_device)
    cast = TimestepEmbedder(32).to(device=precision_device, dtype=dtype)
    assert cast._timestep_frequencies.dtype == torch.float32
    assert cast._timestep_frequencies.device == precision_device
    cast.float()
    # Reload identical weights to isolate the non-persistent frequency buffer.
    cast.load_state_dict(reference.state_dict())
    assert cast._timestep_frequencies.dtype == torch.float32
    torch.testing.assert_close(cast._timestep_frequencies, reference._timestep_frequencies, rtol=0, atol=0)
    timesteps = torch.tensor([0.001, 0.1, 0.5, 0.999], device=precision_device)
    torch.testing.assert_close(cast(timesteps), reference(timesteps), rtol=0, atol=0)
    assert "_timestep_frequencies" not in cast.state_dict()


@pytest.mark.parametrize("init_device", ["cpu", "meta"])
def test_timestep_frequencies_survive_materialization(init_device, precision_device):
    reference = TimestepEmbedder(32).to(device=precision_device)
    with torch.device(init_device):
        materialized = TimestepEmbedder(32).to(dtype=torch.bfloat16)
    assert materialized._timestep_frequencies.device.type == init_device
    materialized.to_empty(device=precision_device).float()
    materialized.load_state_dict(reference.state_dict())
    assert materialized._timestep_frequencies.dtype == torch.float32
    assert materialized._timestep_frequencies.device == precision_device
    torch.testing.assert_close(materialized._timestep_frequencies, reference._timestep_frequencies, rtol=0, atol=0)
    timesteps = torch.tensor([0.001, 0.1, 0.5, 0.999], device=precision_device)
    torch.testing.assert_close(materialized(timesteps), reference(timesteps), rtol=0, atol=0)


def test_mot_rope_inv_freq_stays_fp32_across_bf16_cast(precision_device):
    """``.to(bfloat16)`` must not quantize the RoPE table. Generation ids sit near 16000."""
    reference = MotRope(128, rope_theta=5_000_000.0, mrope_section=(24, 20, 20)).to(device=precision_device)
    cast = MotRope(128, rope_theta=5_000_000.0, mrope_section=(24, 20, 20)).to(
        device=precision_device, dtype=torch.bfloat16
    )
    assert cast.inv_freq.dtype == torch.float32
    assert cast.inv_freq.device == precision_device
    torch.testing.assert_close(cast.inv_freq, reference.inv_freq)

    position_ids = torch.tensor([[16000.0], [0.0], [1.0]], device=precision_device)
    reference_cos, reference_sin = reference(position_ids)
    cast_cos, cast_sin = cast(position_ids)
    torch.testing.assert_close(cast_cos, reference_cos)
    torch.testing.assert_close(cast_sin, reference_sin)

    with torch.device("meta"):
        meta = MotRope(128, rope_theta=5_000_000.0, mrope_section=(24, 20, 20))
    materialized = meta.to_empty(device=precision_device).to(dtype=torch.bfloat16)
    assert materialized.inv_freq.dtype == torch.float32
    assert materialized.inv_freq.device == precision_device
    torch.testing.assert_close(materialized.inv_freq, reference.inv_freq)


def test_mot_rope_writes_rebuilt_inv_freq_back(precision_device):
    rope = MotRope(128, rope_theta=5_000_000.0, mrope_section=(24, 20, 20))
    rope.inv_freq = torch.empty_like(rope.inv_freq, dtype=torch.bfloat16)
    position_ids = torch.tensor([[16000.0], [0.0], [1.0]], device=precision_device)
    rope(position_ids)
    assert rope.inv_freq.dtype == torch.float32
    assert rope.inv_freq.device == precision_device
    rebuilt = rope.inv_freq
    rope(position_ids)
    assert rope.inv_freq is rebuilt


def test_action_positions_follow_source_frames_not_latent_frames():
    """16 action steps are not the 5 latent frames of a 17-frame clip."""
    offset = 10.0
    video = build_latent_position_ids(
        5,
        2,
        2,
        fps=20.0,
        base_fps=24.0,
        temporal_compression_factor=4,
        enable_fps_modulation=True,
        temporal_offset=offset,
    )
    action = build_action_position_ids(
        16,
        fps=20.0,
        base_fps=24.0,
        base_temporal_compression_factor=4,
        start_frame_offset=1,
        temporal_offset=offset,
    )
    assert action.shape == (3, 16)
    assert video.shape[1] == 5 * 2 * 2
    # Latent frame i sits at i * 1.2. Action step i sits at (i + 1) * 0.3.
    torch.testing.assert_close(video[0, 0], torch.tensor(offset))
    torch.testing.assert_close(video[0, 2 * 2], torch.tensor(offset + 1.2))
    torch.testing.assert_close(action[0, 0], torch.tensor(offset + 0.3))
    torch.testing.assert_close(action[0, 1] - action[0, 0], torch.tensor(0.3))
    assert not torch.equal(action[0, 0], video[0, 2 * 2])


def test_policy_sample_keeps_the_pad_clean_and_frame_zero_clean():
    connector = _modules()["cosmos3_flow_connector"]
    latent = torch.randn(LATENT_CHANNELS, 5, 4, 4)
    action = torch.randn(16, connector.config.action_dim)
    action[:, 10:] = 0
    noisy, _, video_masks, action_noisy, action_targets, action_masks, _ = connector.sample_policy(
        [latent], [action], [10], [WAM_ACTION_MODE]
    )
    assert tuple(video_masks[0].shape) == (5, 1, 1)
    assert float(video_masks[0][0]) == 1.0
    assert torch.count_nonzero(video_masks[0][1:]) == 0
    assert tuple(action_masks[0].shape) == (16, 1)
    assert torch.count_nonzero(action_masks[0]) == 0
    assert torch.count_nonzero(action_noisy[0][:, 10:]) == 0
    assert torch.count_nonzero(action_targets[0][:, 10:]) == 0
    assert torch.count_nonzero(noisy[0]) > 0


def test_wam_with_an_initial_state_keeps_that_row_clean():
    modules = _modules()
    connector = modules["cosmos3_flow_connector"]
    latent = torch.randn(LATENT_CHANNELS, 9, 4, 4)
    action = torch.randn(33, connector.config.action_dim)
    action[:, 8:] = 0
    _, _, video_masks, action_noisy, _, action_masks, _ = connector.sample_policy(
        [latent], [action], [8], [WAM_ACTION_MODE]
    )
    assert float(video_masks[0][0]) == 1.0
    assert torch.count_nonzero(video_masks[0][1:]) == 0
    assert float(action_masks[0][0]) == 1.0
    assert torch.count_nonzero(action_masks[0][1:]) == 0
    expected = action.clone()
    expected[:, 8:] = 0
    torch.testing.assert_close(action_noisy[0][:1], expected[:1])
    assert torch.count_nonzero(action_noisy[0][1:, :8] - expected[1:, :8]) > 0
    conversation = [
        [
            ConversationItem(type="text", value=torch.randn(4, 64), role="user"),
            ConversationItem(
                type="video",
                value=torch.randn(9 * 2 * 2, 64),
                role="user",
                meta={LATENT_KEY: True, FPS_KEY: 15.0, LATENT_SHAPE_KEY: tuple(latent.shape)},
            ),
            ConversationItem(
                type="action",
                value=action,
                role="user",
                meta={
                    DOMAIN_ID_KEY: 8,
                    RAW_ACTION_DIM_KEY: 8,
                    ACTION_FPS_KEY: 15.0,
                    ACTION_MODE_KEY: WAM_ACTION_MODE,
                },
            ),
        ]
    ]
    packed = modules["cosmos3_mot"].forward_pre(conversation_list=conversation)
    assert packed["action_start_frame_offset"] == [0]
    assert packed["action_lengths"] == [33]


def test_forward_dynamics_sample_keeps_frame_zero_and_the_action_clean():
    connector = _modules()["cosmos3_flow_connector"]
    latent = torch.randn(LATENT_CHANNELS, 5, 4, 4)
    action = torch.randn(16, connector.config.action_dim)
    noisy, _, video_masks, action_noisy, _, action_masks, _ = connector.sample_policy(
        [latent],
        [action],
        [10],
        [FORWARD_DYNAMICS_ACTION_MODE],
        num_history_actions=2,
    )
    torch.testing.assert_close(noisy[0][:, :1], latent[:, :1])
    assert torch.count_nonzero(noisy[0][:, 1:] - latent[:, 1:]) > 0
    assert float(video_masks[0][0]) == 1.0
    assert torch.count_nonzero(video_masks[0][1:]) == 0
    assert torch.count_nonzero(action_masks[0] - 1) == 0
    expected = action.clone()
    expected[:, 10:] = 0
    torch.testing.assert_close(action_noisy[0], expected)


def test_inverse_dynamics_sample_keeps_the_video_clean_and_noises_the_action():
    connector = _modules()["cosmos3_flow_connector"]
    latent = torch.randn(LATENT_CHANNELS, 5, 4, 4)
    action = torch.randn(16, connector.config.action_dim)
    noisy, _, video_masks, action_noisy, _, action_masks, _ = connector.sample_policy(
        [latent],
        [action],
        [10],
        [INVERSE_DYNAMICS_ACTION_MODE],
        num_history_actions=2,
    )
    torch.testing.assert_close(noisy[0], latent)
    assert torch.count_nonzero(video_masks[0] - 1) == 0
    assert torch.count_nonzero(action_masks[0][:2] - 1) == 0
    assert torch.count_nonzero(action_masks[0][2:]) == 0
    expected = action.clone()
    expected[:, 10:] = 0
    torch.testing.assert_close(action_noisy[0][:2], expected[:2])
    assert torch.count_nonzero(action_noisy[0][2:, :10] - expected[2:, :10]) > 0
    assert torch.count_nonzero(action_noisy[0][:, 10:]) == 0


def _assert_nonzero_gradients(module: torch.nn.Module) -> None:
    for name, parameter in module.named_parameters():
        gradient = parameter.grad
        assert gradient is not None and torch.isfinite(gradient).all(), name
        assert torch.count_nonzero(gradient) > 0, name


def test_policy_losses_are_finite_and_the_action_projection_learns(precision_device: torch.device) -> None:
    modules = _modules(with_action=True)
    connector = modules["cosmos3_flow_connector"].to(precision_device)
    action_module = modules["cosmos3_action"].to(precision_device)
    mot = modules["cosmos3_mot"].to(precision_device)
    mot.freeze_model()
    connector.train()
    action_module.train()
    mot.train()
    latent = torch.randn(LATENT_CHANNELS, 5, 4, 4)
    action = torch.zeros(16, action_module.config.action_dim)
    action[:, :10] = torch.randn(16, 10)
    conversation = [
        [
            ConversationItem(type="text", value=torch.randn(4, 64), role="user"),
            ConversationItem(
                type="video",
                value=latent,
                role="user",
                meta={LATENT_KEY: True, FPS_KEY: 20.0},
            ),
            ConversationItem(
                type="action",
                value=action,
                role="user",
                meta={
                    DOMAIN_ID_KEY: 5,
                    RAW_ACTION_DIM_KEY: 10,
                    ACTION_FPS_KEY: 20.0,
                    ACTION_MODE_KEY: WAM_ACTION_MODE,
                },
            ),
        ]
    ]
    batch = {"conversation_list": conversation}
    inputs = connector.embed_policy_pre(**batch)
    assert inputs["latents"][0].device == inputs["actions"][0].device == precision_device
    embedded = connector.embed_policy(**inputs)
    batch.update(connector.embed_policy_post(**embedded))
    prompt, clip, action_item = batch["conversation_list"][0]
    # The text encoder normally supplies the prompt on the MoT device.
    prompt.value = prompt.value.to(precision_device)
    assert clip.value.device == action_item.value.device == precision_device
    assert tuple(batch["video_mask"][0].shape) == (5, 1, 1)
    assert float(batch["video_mask"][0][0]) == 1.0
    assert clip.value.shape == (5 * 2 * 2, connector.config.hidden_size)
    assert action_item.value.shape == action.shape
    assert torch.count_nonzero(action_item.value[:, :10] - action[:, :10].to(precision_device)) > 0
    assert torch.count_nonzero(action_item.value[:, 10:]) == 0
    assert len(batch["time_embeddings"]) == 1
    action_hidden = action_module.embed(**action_module.embed_pre(**batch))
    batch.update(action_module.embed_post(**action_hidden))
    assert action_item.value.shape == (16, action_module.config.hidden_size)
    packed = mot.forward_pre(**batch)
    assert packed["action_lengths"] == [16]
    assert packed["action_start_frame_offset"] == [1]
    assert int(packed["hidden_gen"].shape[0]) == 5 * 2 * 2 + 16
    batch.update(mot.forward_post(**mot(**packed)))
    assert clip.meta[GEN_LENGTH_KEY] == 5 * 2 * 2
    assert action_item.meta[GEN_LENGTH_KEY] == 16
    video = connector.decode_policy(**connector.decode_policy_pre(**batch))
    assert set(video) == {"video_loss", "_loss"}
    torch.testing.assert_close(video["_loss"], video["video_loss"])
    batch.update(connector.post_forward("decode_policy", **video))
    video_loss = batch.pop("_loss")
    decoded = action_module.decode(**action_module.decode_pre(**batch))
    assert set(decoded) == {"action_loss", "_loss"}
    torch.testing.assert_close(decoded["_loss"], decoded["action_loss"])
    batch.update(action_module.post_forward("decode", **decoded))
    assert torch.isfinite(batch["video_loss"])
    assert torch.isfinite(batch["action_loss"])
    loss = video_loss + batch.pop("_loss")
    assert torch.isfinite(loss)
    loss.backward()
    _assert_nonzero_gradients(action_module)


def test_video_forward_has_no_action_parameters():
    modules = _modules()
    assert "cosmos3_action" not in modules
    for module in modules.values():
        assert not any(name.startswith("action_") for name, _ in module.named_parameters())
    connector = modules["cosmos3_flow_connector"]
    mot = modules["cosmos3_mot"]
    text = modules["cosmos3_text_encoder"]
    connector.train()
    mot.train()
    conversation = _conversation(_samples())
    for sample, items in zip(_samples(), conversation):
        items[0].value = text.embed_tokens(sample["ids"])
    batch = {"conversation_list": conversation}
    embedded = connector.embed_latent(**connector.embed_latent_pre(**batch))
    batch.update(connector.embed_latent_post(**embedded))
    packed = mot.forward_pre(**batch)
    assert "action_lengths" not in packed
    batch.update(mot.forward_post(**mot(**packed)))
    loss = connector.decode_velocity(**connector.decode_velocity_pre(**batch))["_loss"]
    loss.backward()
    assert connector.proj_out.weight.grad is not None


def test_online_wam_graph_trains_the_action():
    """The shared action DAG, with the recipe's video loss dropped, still trains the action."""
    import yaml

    modules = _modules(with_action=True)
    connector = modules["cosmos3_flow_connector"]
    action_module = modules["cosmos3_action"]
    mot = modules["cosmos3_mot"]
    connector.config.loss_scale = 0
    mot.freeze_model()
    modules["cosmos3_vae"] = Cosmos3Vae(
        Cosmos3VaeConfig(
            vae_config={
                "base_dim": 4,
                "decoder_base_dim": 4,
                "z_dim": LATENT_CHANNELS,
                "dim_mult": [1, 2],
                "num_res_blocks": 1,
                "temperal_downsample": [False],
                "latents_mean": [0.0, 0.0],
                "latents_std": [1.0, 1.0],
            }
        )
    ).eval()
    latent = torch.randn(LATENT_CHANNELS, 5, 4, 4)
    action = torch.zeros(16, action_module.config.action_dim)
    action[:, :10] = torch.randn(16, 10)
    conversation = [
        [
            ConversationItem(type="text", value=torch.randint(0, 128, (4,)), role="user"),
            ConversationItem(
                type="video",
                value=latent,
                role="user",
                meta={LATENT_KEY: True, FPS_KEY: 20.0},
            ),
            ConversationItem(
                type="action",
                value=action,
                role="user",
                meta={
                    DOMAIN_ID_KEY: 5,
                    RAW_ACTION_DIM_KEY: 10,
                    ACTION_FPS_KEY: 20.0,
                    ACTION_MODE_KEY: WAM_ACTION_MODE,
                },
            ),
        ]
    ]
    graph = yaml.safe_load(
        (
            Path(__file__).parents[4] / "configs/seed_omni/Cosmos3/cosmos3_nano/train/graph_online_action.yaml"
        ).read_text()
    )
    model = OmniModel(
        OmniConfig(
            _module_entries={name: {"model_path": name} for name in modules},
            training_graphs={"online_training": graph},
            generation_graphs={},
            train_type="online_training",
        ),
        modules,
    )
    model.train()
    batch = {"conversation_list": conversation}
    out = model(batch)
    assert batch["video_loss"].detach().item() == 0.0
    assert torch.isfinite(batch["action_loss"])
    assert torch.isfinite(out["loss"])
    torch.testing.assert_close(out["loss"], batch["action_loss"])
    out["loss"].backward()
    _assert_nonzero_gradients(action_module)


def test_online_forward_dynamics_graph_trains_the_video():
    """The shared action DAG trains the later video frames and leaves the action loss at 0."""
    import yaml

    modules = _modules(with_action=True)
    connector = modules["cosmos3_flow_connector"]
    action_module = modules["cosmos3_action"]
    mot = modules["cosmos3_mot"]
    connector.config.loss_scale = 10
    mot.freeze_model()
    modules["cosmos3_vae"] = Cosmos3Vae(
        Cosmos3VaeConfig(
            vae_config={
                "base_dim": 4,
                "decoder_base_dim": 4,
                "z_dim": LATENT_CHANNELS,
                "dim_mult": [1, 2],
                "num_res_blocks": 1,
                "temperal_downsample": [False],
                "latents_mean": [0.0, 0.0],
                "latents_std": [1.0, 1.0],
            }
        )
    ).eval()
    latent = torch.randn(LATENT_CHANNELS, 5, 4, 4)
    action = torch.zeros(16, action_module.config.action_dim)
    action[:, :10] = torch.randn(16, 10)
    conversation = [
        [
            ConversationItem(type="text", value=torch.randint(0, 128, (4,)), role="user"),
            ConversationItem(
                type="video",
                value=latent,
                role="user",
                meta={LATENT_KEY: True, FPS_KEY: 20.0},
            ),
            ConversationItem(
                type="action",
                value=action,
                role="user",
                meta={
                    DOMAIN_ID_KEY: 5,
                    RAW_ACTION_DIM_KEY: 10,
                    ACTION_FPS_KEY: 20.0,
                    ACTION_MODE_KEY: FORWARD_DYNAMICS_ACTION_MODE,
                },
            ),
        ]
    ]
    graph = yaml.safe_load(
        (
            Path(__file__).parents[4] / "configs/seed_omni/Cosmos3/cosmos3_nano/train/graph_online_action.yaml"
        ).read_text()
    )
    model = OmniModel(
        OmniConfig(
            _module_entries={name: {"model_path": name} for name in modules},
            training_graphs={"online_training": graph},
            generation_graphs={},
            train_type="online_training",
        ),
        modules,
    )
    model.train()
    batch = {"conversation_list": conversation}
    out = model(batch)
    assert batch["action_loss"].detach().item() == 0.0
    assert torch.isfinite(batch["video_loss"])
    assert batch["video_loss"].detach().item() != 0.0
    assert torch.isfinite(out["loss"])
    torch.testing.assert_close(out["loss"], batch["video_loss"])
    out["loss"].backward()
    video_gradient = dict(connector.named_parameters())["proj_out.weight"].grad
    assert video_gradient is not None and torch.isfinite(video_gradient).all()
    assert torch.count_nonzero(video_gradient) > 0
    for name, parameter in action_module.action_proj_out.named_parameters():
        assert parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0, name


def test_online_inverse_dynamics_graph_trains_the_action():
    """The shared action DAG trains the action and leaves the fully conditioned video at loss 0."""
    import yaml

    modules = _modules(with_action=True)
    connector = modules["cosmos3_flow_connector"]
    action_module = modules["cosmos3_action"]
    mot = modules["cosmos3_mot"]
    connector.config.loss_scale = 0
    mot.freeze_model()
    modules["cosmos3_vae"] = Cosmos3Vae(
        Cosmos3VaeConfig(
            vae_config={
                "base_dim": 4,
                "decoder_base_dim": 4,
                "z_dim": LATENT_CHANNELS,
                "dim_mult": [1, 2],
                "num_res_blocks": 1,
                "temperal_downsample": [False],
                "latents_mean": [0.0, 0.0],
                "latents_std": [1.0, 1.0],
            }
        )
    ).eval()
    latent = torch.randn(LATENT_CHANNELS, 5, 4, 4)
    action = torch.zeros(16, action_module.config.action_dim)
    action[:, :10] = torch.randn(16, 10)
    conversation = [
        [
            ConversationItem(type="text", value=torch.randint(0, 128, (4,)), role="user"),
            ConversationItem(
                type="video",
                value=latent,
                role="user",
                meta={LATENT_KEY: True, FPS_KEY: 20.0},
            ),
            ConversationItem(
                type="action",
                value=action,
                role="user",
                meta={
                    DOMAIN_ID_KEY: 5,
                    RAW_ACTION_DIM_KEY: 10,
                    ACTION_FPS_KEY: 20.0,
                    ACTION_MODE_KEY: INVERSE_DYNAMICS_ACTION_MODE,
                },
            ),
        ]
    ]
    graph = yaml.safe_load(
        (
            Path(__file__).parents[4] / "configs/seed_omni/Cosmos3/cosmos3_nano/train/graph_online_action.yaml"
        ).read_text()
    )
    model = OmniModel(
        OmniConfig(
            _module_entries={name: {"model_path": name} for name in modules},
            training_graphs={"online_training": graph},
            generation_graphs={},
            train_type="online_training",
        ),
        modules,
    )
    model.train()
    batch = {"conversation_list": conversation}
    out = model(batch)
    assert batch["video_loss"].detach().item() == 0.0
    assert torch.isfinite(batch["action_loss"])
    assert batch["action_loss"].detach().item() != 0.0
    assert torch.isfinite(out["loss"])
    torch.testing.assert_close(out["loss"], batch["action_loss"])
    out["loss"].backward()
    _assert_nonzero_gradients(action_module)
    # All video rows are clean, so only the action path can train the shared time embedder.
    _assert_nonzero_gradients(connector.time_embedder)
    video_gradient = dict(connector.named_parameters())["proj_out.weight"].grad
    assert video_gradient is None or torch.count_nonzero(video_gradient) == 0


def test_joint_batch_counts_each_drawn_mode():
    """loss_scale 0 drops wam video, and a forward-dynamics sample in the same batch still trains video."""
    import yaml

    modules = _modules(with_action=True)
    connector = modules["cosmos3_flow_connector"]
    action_module = modules["cosmos3_action"]
    mot = modules["cosmos3_mot"]
    connector.config.loss_scale = 0
    mot.freeze_model()
    assert connector._policy_video_loss_scale(WAM_ACTION_MODE) == 0.0
    assert connector._policy_video_loss_scale(FORWARD_DYNAMICS_ACTION_MODE) == 10.0
    assert connector._policy_video_loss_scale(INVERSE_DYNAMICS_ACTION_MODE) == 0.0
    connector.config.loss_scale = 4
    assert connector._policy_video_loss_scale(FORWARD_DYNAMICS_ACTION_MODE) == 4.0
    connector.config.loss_scale = 0
    modules["cosmos3_vae"] = Cosmos3Vae(
        Cosmos3VaeConfig(
            vae_config={
                "base_dim": 4,
                "decoder_base_dim": 4,
                "z_dim": LATENT_CHANNELS,
                "dim_mult": [1, 2],
                "num_res_blocks": 1,
                "temperal_downsample": [False],
                "latents_mean": [0.0, 0.0],
                "latents_std": [1.0, 1.0],
            }
        )
    ).eval()

    def _sample(mode: str) -> list[ConversationItem]:
        latent = torch.randn(LATENT_CHANNELS, 5, 4, 4)
        action = torch.zeros(16, action_module.config.action_dim)
        action[:, :10] = torch.randn(16, 10)
        return [
            ConversationItem(type="text", value=torch.randint(0, 128, (4,)), role="user"),
            ConversationItem(type="video", value=latent, role="user", meta={LATENT_KEY: True, FPS_KEY: 20.0}),
            ConversationItem(
                type="action",
                value=action,
                role="user",
                meta={
                    DOMAIN_ID_KEY: 5,
                    RAW_ACTION_DIM_KEY: 10,
                    ACTION_FPS_KEY: 20.0,
                    ACTION_MODE_KEY: mode,
                },
            ),
        ]

    conversation = [
        _sample(WAM_ACTION_MODE),
        _sample(FORWARD_DYNAMICS_ACTION_MODE),
        _sample(INVERSE_DYNAMICS_ACTION_MODE),
    ]
    graph = yaml.safe_load(
        (
            Path(__file__).parents[4] / "configs/seed_omni/Cosmos3/cosmos3_nano/train/graph_online_action.yaml"
        ).read_text()
    )
    model = OmniModel(
        OmniConfig(
            _module_entries={name: {"model_path": name} for name in modules},
            training_graphs={"online_training": graph},
            generation_graphs={},
            train_type="online_training",
        ),
        modules,
    )
    model.train()
    batch = {"conversation_list": conversation}
    out = model(batch)
    assert torch.isfinite(batch["video_loss"]) and batch["video_loss"].detach().item() != 0.0
    assert torch.isfinite(batch["action_loss"]) and batch["action_loss"].detach().item() != 0.0
    assert torch.isfinite(out["loss"])
    assert set(out["losses"]) == {"cosmos3_flow_connector.decode_policy", "cosmos3_action.decode"}
    torch.testing.assert_close(out["losses"]["cosmos3_flow_connector.decode_policy"], batch["video_loss"])
    torch.testing.assert_close(out["losses"]["cosmos3_action.decode"], batch["action_loss"])
    torch.testing.assert_close(out["loss"], batch["video_loss"] + batch["action_loss"])
    out["loss"].backward()
    video_gradient = dict(connector.named_parameters())["proj_out.weight"].grad
    action_gradient = action_module.action_proj_out.fc.weight.grad
    assert video_gradient is not None and torch.count_nonzero(video_gradient) > 0
    assert action_gradient is not None and torch.count_nonzero(action_gradient) > 0


@pytest.mark.parametrize("mode", ["wam", "forward_dynamics"])
def test_droid_recipe_selects_mode_without_changing_the_graph(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from veomni.arguments.omni_arguments_types import OmniArguments
    from veomni.arguments.omni_parser import parse_omni_args

    root = Path("configs/seed_omni/Cosmos3/cosmos3_nano/train")
    monkeypatch.chdir(Path(__file__).parents[4])
    argv = ["train_omni.py", str(root / "droid.yaml")]
    if mode == "forward_dynamics":
        argv += [
            "--data.train_path",
            "dataset/DROID_mini/seedomni_windows/dynamics",
            "--data.mm_configs.mode",
            mode,
            "--train.checkpoint.output_dir",
            f"outputs/cosmos3_nano_droid_{mode}",
            "--train.wandb.name",
            f"cosmos3_nano_droid_{mode}",
        ]
    monkeypatch.setattr(sys, "argv", argv)
    args = parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
    assert args.data.dataset_name == args.data.datasets_type == "mapping"
    assert args.data.source_name == "cosmos3_droid"
    assert args.data.mm_configs["data_dir"] == "dataset/DROID_mini"
    directory = "wam" if mode == "wam" else "dynamics"
    assert args.data.train_path == f"dataset/DROID_mini/seedomni_windows/{directory}"
    assert args.data.mm_configs["mode"] == mode
    assert args.data.mm_configs["fps"] is None
    assert not Path(args.data.train_path).is_absolute()
    assert args.train.checkpoint.output_dir == f"outputs/cosmos3_nano_droid_{mode}"
    assert args.train.wandb.name == f"cosmos3_nano_droid_{mode}"
    assert args.model.launcher_config("train_graph") == str(root / "graph_online_action.yaml")
    droid = args.model.launcher_config("modules")
    assert droid["cosmos3_flow_connector"]["model_config"]["loss_scale"] == 10
    assert droid["cosmos3_flow_connector"]["model_config"]["resolution"] == "480"
    assert droid["cosmos3_vae"]["processor_config"]["sample_fps"] == 15


def test_only_action_recipes_include_the_action_module():
    import yaml

    root = Path(__file__).parents[4] / "configs/seed_omni/Cosmos3/cosmos3_nano/train"
    for name in ("modules_t2v.yaml", "modules_offline_embedding_t2v.yaml"):
        t2v = yaml.safe_load((root / name).read_text())
        assert "cosmos3_action" not in t2v
    action = yaml.safe_load((root / "modules_droid.yaml").read_text())
    assert "cosmos3_action" in action


@pytest.mark.parametrize(
    "name",
    [
        "modules_t2v.yaml",
        "modules_droid.yaml",
        "modules_offline_embedding_t2v.yaml",
    ],
)
def test_only_the_mot_recomputes(name):
    """The recipes turn recompute on globally; modules without decoder blocks must opt out."""
    import yaml

    path = Path(__file__).parents[4] / "configs/seed_omni/Cosmos3/cosmos3_nano/train" / name
    modules = yaml.safe_load(path.read_text())
    for module, entry in modules.items():
        enabled = entry.get("accelerator", {}).get("gradient_checkpointing", {}).get("enable", True)
        assert enabled == (module == "cosmos3_mot"), module


def test_cfg_dropout_is_a_function_of_the_seed_and_the_row():
    """The same rows drop in every worker, process and resume; the rate holds over many rows."""
    from veomni.data.seed_omni.preprocess import cosmos3_t2v_preprocess

    def dropped(seed):
        rows = [
            {"vision_path": f"v/{index}.mp4", "t2w_windows": [{"caption": f"clip {index}"}]} for index in range(2000)
        ]
        return [
            cosmos3_t2v_preprocess(row, row, cfg_dropout_rate=0.1, cfg_dropout_seed=seed)[0][0][1][1] == ""
            for row in rows
        ]

    first = dropped(42)
    assert first == dropped(42)
    assert first != dropped(43)
    assert 150 < sum(first) < 250
