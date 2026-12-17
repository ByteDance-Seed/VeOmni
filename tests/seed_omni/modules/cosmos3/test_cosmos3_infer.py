"""Cosmos3-Nano text-to-video inference: the FSM, CFG, and the VAE denormalize."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.launch_utils import spawn_with_rendezvous
from veomni.data.seed_omni.utils.action_meta import (
    ACTION_FPS_KEY,
    DOMAIN_ID_KEY,
    FORWARD_DYNAMICS_ACTION_MODE,
    INVERSE_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
    WAM_ACTION_MODE,
)
from veomni.data.seed_omni.utils.media_metadata import VIDEO_METADATA_KEY, VideoMetadata
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.graphs.base import NodeDef
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.cosmos3.action.configuration import Cosmos3ActionConfig
from veomni.models.seed_omni.modules.cosmos3.action.modeling import Cosmos3Action
from veomni.models.seed_omni.modules.cosmos3.flow_connector.configuration import Cosmos3FlowConnectorConfig
from veomni.models.seed_omni.modules.cosmos3.flow_connector.mixins.common import _output_fps, _positive_rate
from veomni.models.seed_omni.modules.cosmos3.flow_connector.mixins.forward_dynamics import _forward_dynamics_action
from veomni.models.seed_omni.modules.cosmos3.flow_connector.modeling import (
    Cosmos3FlowConnector,
    combine_cfg,
    video_latent_shape,
)
from veomni.models.seed_omni.modules.cosmos3.item_meta import FPS_KEY, LATENT_KEY
from veomni.models.seed_omni.modules.cosmos3.mot.configuration import Cosmos3MotConfig
from veomni.models.seed_omni.modules.cosmos3.mot.modeling import Cosmos3Mot
from veomni.models.seed_omni.modules.cosmos3.text_encoder.chat_template import Cosmos3ChatTemplate
from veomni.models.seed_omni.modules.cosmos3.text_encoder.configuration import Cosmos3TextEncoderConfig
from veomni.models.seed_omni.modules.cosmos3.text_encoder.modeling import Cosmos3TextEncoder
from veomni.models.seed_omni.modules.cosmos3.vae.configuration import Cosmos3VaeConfig
from veomni.models.seed_omni.modules.cosmos3.vae.modeling import Cosmos3Vae
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.seed_omni.utils.executor import execute_generation_node

from .test_cosmos3 import _accelerator_device, _modules


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

_GRAPH = "configs/seed_omni/Cosmos3/cosmos3_nano/infer/graph_t2v.yaml"
_TINY_MOT = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 96,
    "mrope_section": (4, 2, 2),
    "unified_3d_mrope_temporal_modality_margin": 15,
    "latent_patch_size": 1,
}


class _Tokenizer:
    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=True,
        add_vision_id=False,
        return_dict=False,
    ):
        del tokenize, add_generation_prompt, add_vision_id, return_dict
        text = messages[0]["content"]
        return [3] if text == "" else [3, 4]


def test_video_shape_rejects_a_side_the_patch_cannot_cut():
    with pytest.raises(ValueError, match="multiples of 32"):
        video_latent_shape(num_frames=189, height=720, width=1280, latent_channels=48)


def test_video_shape_counts_wan_latent_frames():
    assert video_latent_shape(num_frames=17, height=256, width=448, latent_channels=48) == (48, 5, 16, 28)


@pytest.mark.parametrize("overrides", [{"spatial_scale": 8}, {"temporal_scale": 2}])
def test_t2v_rejects_incompatible_vae_compression(overrides):
    connector = Cosmos3FlowConnector(Cosmos3FlowConnectorConfig(hidden_size=8))
    prompt = torch.zeros(2, 8)
    with pytest.raises(ValueError, match="compression"):
        connector.prepare_denoise_query(
            conversation_list=[ConversationItem(type="text", value=prompt, role="user")],
            negative_hidden=prompt,
            generation_kwargs={"num_frames": 5, "height": 32, "width": 32, "num_inference_steps": 1, **overrides},
        )
    assert connector._denoise_state is None


def test_t2v_ignores_resolution_and_rejects_fractional_fps():
    connector = Cosmos3FlowConnector(Cosmos3FlowConnectorConfig(hidden_size=8))
    prompt = torch.zeros(2, 8)
    conversation = [ConversationItem(type="text", value=prompt, role="user")]
    with pytest.raises(ValueError, match="whole number"):
        connector.prepare_denoise_query(
            conversation_list=conversation,
            negative_hidden=prompt,
            generation_kwargs={"num_frames": 5, "height": 32, "width": 32, "num_inference_steps": 1, "fps": 29.97},
        )
    assert connector._denoise_state is None
    connector.prepare_denoise_query(
        conversation_list=conversation,
        negative_hidden=prompt,
        generation_kwargs={
            "num_frames": 5,
            "height": 32,
            "width": 32,
            "num_inference_steps": 2,
            "resolution": "512",
            "flow_shift": 10.0,
        },
    )
    state = connector._denoise_state
    assert state is not None
    assert state.fps == 24
    assert state.scheduler.config.flow_shift == pytest.approx(10.0)
    assert state.scheduler.begin_index == 0
    assert not state.latents.requires_grad


def test_t2v_rejects_too_many_inference_steps():
    connector = Cosmos3FlowConnector(Cosmos3FlowConnectorConfig(hidden_size=8))
    prompt = torch.zeros(2, 8)
    limit = int(connector.config.num_train_timesteps)
    with pytest.raises(ValueError, match=f"1..{limit}"):
        connector.prepare_denoise_query(
            conversation_list=[ConversationItem(type="text", value=prompt, role="user")],
            negative_hidden=prompt,
            generation_kwargs={
                "num_frames": 5,
                "height": 32,
                "width": 32,
                "num_inference_steps": limit + 1,
            },
        )
    assert connector._denoise_state is None


def test_repeated_first_timestep_still_finishes():
    """900 linspace steps repeat the first value. The begin index keeps the last step alive."""
    connector = Cosmos3FlowConnector(Cosmos3FlowConnectorConfig(hidden_size=8))
    prompt = torch.zeros(2, 8)
    connector.prepare_denoise_query(
        conversation_list=[ConversationItem(type="text", value=prompt, role="user")],
        negative_hidden=prompt,
        generation_kwargs={"num_frames": 5, "height": 32, "width": 32, "num_inference_steps": 900},
    )
    state = connector._denoise_state
    assert state is not None
    scheduler = state.scheduler
    assert scheduler.begin_index == 0
    assert int(scheduler.timesteps[0]) == int(scheduler.timesteps[1])
    latents = state.latents
    velocity = torch.zeros_like(latents)
    for index, timestep in enumerate(scheduler.timesteps):
        latents = scheduler.step(velocity, timestep, latents).prev_sample
        assert scheduler.step_index == index + 1


def test_cfg_mix_is_the_negative_plus_scaled_delta():
    positive = torch.tensor([1.0, 3.0])
    negative = torch.tensor([0.0, 1.0])
    torch.testing.assert_close(combine_cfg(positive, negative, 2.0), torch.tensor([2.0, 5.0]))


def test_denormalize_inverts_the_encode_affine():
    vae = Cosmos3Vae.__new__(Cosmos3Vae)
    vae.config = Cosmos3VaeConfig(vae_config={"latents_mean": [0.5, -0.25], "latents_std": [2.0, 4.0]})
    raw = torch.tensor([1.5, -0.25]).reshape(2, 1, 1, 1)
    mean = torch.tensor([0.5, -0.25]).reshape(2, 1, 1, 1)
    std = torch.tensor([2.0, 4.0]).reshape(2, 1, 1, 1)
    normalized = (raw - mean) / std
    denormalized = vae.denormalize_latent(normalized)
    torch.testing.assert_close(denormalized[0], raw)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("accelerator", marks=pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator")))],
)
def test_real_vae_decode_preserves_video_shape_and_metadata(device):
    target = torch.device("cpu") if device == "cpu" else _accelerator_device()
    vae = (
        Cosmos3Vae(
            Cosmos3VaeConfig(
                vae_config={
                    "base_dim": 4,
                    "decoder_base_dim": 4,
                    "z_dim": 2,
                    "dim_mult": [1, 2, 2],
                    "num_res_blocks": 1,
                    "temperal_downsample": [True, False],
                    "scale_factor_spatial": 4,
                    "scale_factor_temporal": 2,
                    "latents_mean": [0.0, 0.0],
                    "latents_std": [1.0, 1.0],
                }
            )
        )
        .eval()
        .to(target)
    )
    shape = video_latent_shape(
        num_frames=5,
        height=16,
        width=16,
        latent_channels=2,
        spatial_scale=vae.vae.spatial_compression_ratio,
        temporal_scale=vae.vae.config.scale_factor_temporal,
        latent_patch_size=1,
    )
    # Keep the latent on CPU so the accelerator case exercises the decoder handoff.
    latent = torch.zeros(shape, device="cpu")
    with torch.inference_mode():
        result = vae.decode_generated(generated_latent=latent, video_fps=24)
    video = result["generated"]
    assert video["value"].shape == (5, 3, 16, 16)
    assert video["value"].dtype == torch.uint8
    assert video["value"].device == target
    metadata = video["meta"][VIDEO_METADATA_KEY]
    assert metadata.total_num_frames == 5 and metadata.fps == 24
    assert metadata.duration == pytest.approx(5 / 24)


def _run_t2v_graph(mot_dtype, connector_dtype, mot_device="cpu"):
    torch.manual_seed(0)
    text = Cosmos3TextEncoder(Cosmos3TextEncoderConfig(vocab_size=32, hidden_size=64, generation_marker_ids=[1, 2]))
    text._tokenizer = _Tokenizer()
    text._chat_template = Cosmos3ChatTemplate(text._tokenizer, generation_marker_ids=[1, 2], max_sequence_length=32)
    mot = Cosmos3Mot(
        Cosmos3MotConfig(
            **_TINY_MOT,
            ops_implementation={
                "attn_implementation": "eager",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            },
        )
    ).to(device=mot_device, dtype=mot_dtype)
    connector = Cosmos3FlowConnector(
        Cosmos3FlowConnectorConfig(hidden_size=64, patch_latent_dim=2, latent_patch_size=1, loss_scale=1.0)
    ).to(dtype=connector_dtype)
    vae = Cosmos3Vae(
        Cosmos3VaeConfig(
            vae_config={
                "base_dim": 4,
                "decoder_base_dim": 4,
                "z_dim": 2,
                "dim_mult": [1, 2],
                "num_res_blocks": 1,
                "temperal_downsample": [False],
                "latents_mean": [0.0, 0.0],
                "latents_std": [1.0, 1.0],
            }
        )
    )

    def _decode(z, return_dict=True):
        del return_dict
        return SimpleNamespace(sample=torch.zeros(z.shape[0], 3, z.shape[2], 4, 4))

    vae.vae.decode = _decode
    grad_enabled: list[bool] = []
    forward = mot.forward

    def _record_grad(*args, **kwargs):
        grad_enabled.append(torch.is_grad_enabled())
        return forward(*args, **kwargs)

    mot.forward = _record_grad
    modules = {
        "cosmos3_text_encoder": text.eval(),
        "cosmos3_mot": mot.eval(),
        "cosmos3_flow_connector": connector.eval(),
        "cosmos3_vae": vae.eval(),
    }
    graph = yaml.safe_load(open(_GRAPH, encoding="utf-8"))
    model = OmniModel(
        OmniConfig(
            _module_entries={name: {"model_path": name} for name in modules},
            training_graphs={},
            generation_graphs={"t2v": graph},
            infer_type="t2v",
        ),
        modules,
    ).eval()
    model.reset()
    generated = model.generate(
        {"conversation_list": [ConversationItem(type="text", value=torch.tensor([3, 4, 1, 2]), role="user")]},
        generation_kwargs={
            "num_frames": 5,
            "height": 16,
            "width": 16,
            "spatial_scale": 16,
            "temporal_scale": 4,
            "num_inference_steps": 2,
            "guidance_scale": 2.0,
            "fps": 24,
            "seed": 0,
            "negative_prompt": "no",
            "resolution": "512",
        },
    )
    assert grad_enabled and not any(grad_enabled)
    videos = [item for item in generated if item["type"] == "video"]
    assert len(videos) == 1
    frames = videos[0]["value"]
    assert frames.dtype == torch.uint8 and frames.shape == (2, 3, 4, 4)
    assert videos[0]["meta"][VIDEO_METADATA_KEY].fps == 24
    assert model.generation_graph.is_done()


@pytest.mark.parametrize(
    "mot_dtype,connector_dtype",
    [(torch.float32, torch.float32), (torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)],
)
def test_t2v_graph_emits_one_uint8_clip(mot_dtype, connector_dtype):
    _run_t2v_graph(mot_dtype, connector_dtype)


def test_wam_graph_emits_the_clip_and_the_action():
    torch.manual_seed(0)
    text = Cosmos3TextEncoder(Cosmos3TextEncoderConfig(vocab_size=32, hidden_size=64, generation_marker_ids=[1, 2]))
    text._tokenizer = _Tokenizer()
    text._chat_template = Cosmos3ChatTemplate(text._tokenizer, generation_marker_ids=[1, 2], max_sequence_length=32)
    mot = Cosmos3Mot(
        Cosmos3MotConfig(
            **_TINY_MOT,
            ops_implementation={
                "attn_implementation": "eager",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            },
        )
    ).eval()
    connector = Cosmos3FlowConnector(
        Cosmos3FlowConnectorConfig(hidden_size=64, patch_latent_dim=2, latent_patch_size=1, loss_scale=0.0)
    ).eval()
    vae = Cosmos3Vae(
        Cosmos3VaeConfig(
            vae_config={
                "base_dim": 4,
                "decoder_base_dim": 4,
                "z_dim": 2,
                "dim_mult": [1, 2],
                "num_res_blocks": 1,
                "temperal_downsample": [False],
                "latents_mean": [0.0, 0.0],
                "latents_std": [1.0, 1.0],
            }
        )
    ).eval()

    def _decode(z, return_dict=True):
        del return_dict
        return SimpleNamespace(sample=torch.zeros(z.shape[0], 3, z.shape[2], 4, 4))

    vae.vae.decode = _decode
    clean = torch.arange(2 * 2 * 4 * 4, dtype=torch.float32).reshape(2, 2, 4, 4)
    modules = {
        "cosmos3_text_encoder": text,
        "cosmos3_mot": mot,
        "cosmos3_flow_connector": connector,
        "cosmos3_action": Cosmos3Action(Cosmos3ActionConfig(hidden_size=64)),
        "cosmos3_vae": vae,
    }
    graph = yaml.safe_load(open("configs/seed_omni/Cosmos3/cosmos3_nano/infer/graph_wam.yaml", encoding="utf-8"))
    model = OmniModel(
        OmniConfig(
            _module_entries={name: {"model_path": name} for name in modules},
            training_graphs={},
            generation_graphs={"wam": graph},
            infer_type="wam",
        ),
        modules,
    ).eval()
    model.reset()
    generated = model.generate(
        {
            "conversation_list": [
                ConversationItem(type="text", value=torch.tensor([3, 4, 1, 2]), role="user"),
                ConversationItem(
                    type="video",
                    value=clean,
                    role="user",
                    meta={"cosmos3_latent": True, "cosmos3_fps": 30000 / 1001},
                ),
            ]
        },
        generation_kwargs={
            "num_inference_steps": 2,
            "guidance_scale": 2.0,
            "seed": 0,
            "negative_prompt": "no",
            "domain_id": 5,
            "raw_action_dim": 4,
            "action_steps": 4,
            "action_fps": 12.5,
            "fps": 20,
        },
    )
    assert model.generation_graph.is_done()
    videos = [item for item in generated if item["type"] == "video"]
    actions = [item for item in generated if item["type"] == "action"]
    assert len(videos) == 1 and len(actions) == 1
    assert videos[0]["value"].dtype == torch.uint8 and videos[0]["value"].shape[0] == 2
    assert videos[0]["meta"][VIDEO_METADATA_KEY].fps == 20
    assert tuple(actions[0]["value"].shape) == (4, 4)
    assert actions[0]["meta"] == {DOMAIN_ID_KEY: 5, RAW_ACTION_DIM_KEY: 4, ACTION_FPS_KEY: 12.5}


@torch.no_grad()
def test_policy_cfg_matches_separate_prompt_forwards() -> None:
    """The action endpoint sees one sample. Only MoT packs and splits CFG branches."""
    mot = _modules()["cosmos3_mot"]
    head = Cosmos3Action(Cosmos3ActionConfig(hidden_size=64, action_dim=8, num_embodiment_domains=3)).eval()
    prompts = (torch.randn(5, 64), torch.randn(2, 64))
    video = torch.randn(8, 64)
    tokens = torch.randn(4, 8)
    time = torch.randn(1, 64)
    mask = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    embedded = head.embed([tokens], [2], [time], [mask])
    action = tokens @ head.action_proj_in.fc.weight[2].view(8, 64) + head.action_proj_in.bias.weight[2]
    action = action + head.action_modality_embed + time * (1 - mask)
    torch.testing.assert_close(embedded["action_hidden"][0], action)
    branches = mot.forward_policy(
        policy_prompt=prompts[0],
        negative_hidden=prompts[1],
        video_hidden=video,
        latent_grid=(2, 2, 2),
        video_fps=15.0,
        action_fps=30.0,
        action_start_frame_offset=1,
        **embedded,
    )
    velocities = head.read_velocity(domain_ids=[2], **branches)["action_velocities"]
    for index, prompt in enumerate(prompts):
        rows = mot(
            prompt,
            torch.cat([video, action]),
            und_lengths=[len(prompt)],
            latent_grids=[(2, 2, 2)],
            fps=[15.0],
            action_lengths=[4],
            action_fps=[30.0],
            action_start_frame_offset=1,
        )["hidden_gen"]
        expected = rows[8:] @ head.action_proj_out.fc.weight[2].view(64, 8) + head.action_proj_out.bias.weight[2]
        torch.testing.assert_close(branches["video_branches"][index], rows[:8], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(velocities[index], expected, atol=1e-5, rtol=1e-5)


_StepModules = tuple[Cosmos3FlowConnector, Cosmos3Mot, Cosmos3Action]


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("accelerator", marks=pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))),
    ]
)
def step_modules(request: pytest.FixtureRequest) -> _StepModules:
    device = torch.device("cpu") if request.param == "cpu" else _accelerator_device()
    connector = Cosmos3FlowConnector(
        Cosmos3FlowConnectorConfig(hidden_size=64, patch_latent_dim=2, latent_patch_size=1)
    ).eval()
    mot = Cosmos3Mot(
        Cosmos3MotConfig(
            **_TINY_MOT,
            ops_implementation={
                "attn_implementation": "eager",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            },
        )
    ).eval()
    head = Cosmos3Action(Cosmos3ActionConfig(hidden_size=64)).eval()
    return connector.to(device), mot.to(device), head.to(device)


def test_wam_step_pins_the_observation_and_clears_the_pad(step_modules: _StepModules) -> None:
    connector, mot, head = step_modules
    clean = torch.randn(2, 2, 4, 4)
    action = torch.randn(4, connector.config.action_dim)
    action[0] = torch.arange(connector.config.action_dim, dtype=torch.float32)
    action[:, 4:] = 0
    prompt = torch.zeros(2, 64)
    conversation = [
        ConversationItem(type="text", value=prompt, role="user"),
        ConversationItem(type="video", value=clean.clone(), role="user", meta={LATENT_KEY: True, FPS_KEY: 20.0}),
        ConversationItem(
            type="action",
            value=action.clone(),
            role="user",
            meta={
                DOMAIN_ID_KEY: 5,
                RAW_ACTION_DIM_KEY: 4,
                ACTION_FPS_KEY: 20.0,
                "action_mode": WAM_ACTION_MODE,
            },
        ),
    ]
    query = connector.prepare_wam_query(
        conversation_list=conversation,
        negative_hidden=prompt,
        generation_kwargs={"num_inference_steps": 2, "num_history_actions": 1, "seed": 0},
    )
    query.update(head.embed(**query))
    query.update(mot.forward_policy(**query))
    query.update(head.read_velocity(**query))
    connector.advance_wam(**query)
    state = connector._wam_state
    assert state is not None
    torch.testing.assert_close(state.latents[:, :1], clean[:, :1].to(connector.device))
    torch.testing.assert_close(state.action[:1], action[:1].to(connector.device))
    assert torch.count_nonzero(state.action[:, 4:]) == 0


def test_forward_dynamics_graph_emits_only_the_clip():
    torch.manual_seed(0)
    text = Cosmos3TextEncoder(Cosmos3TextEncoderConfig(vocab_size=32, hidden_size=64, generation_marker_ids=[1, 2]))
    text._tokenizer = _Tokenizer()
    text._chat_template = Cosmos3ChatTemplate(text._tokenizer, generation_marker_ids=[1, 2], max_sequence_length=32)
    mot = Cosmos3Mot(
        Cosmos3MotConfig(
            **_TINY_MOT,
            ops_implementation={
                "attn_implementation": "eager",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            },
        )
    ).eval()
    connector = Cosmos3FlowConnector(
        Cosmos3FlowConnectorConfig(hidden_size=64, patch_latent_dim=2, latent_patch_size=1, loss_scale=0.0)
    ).eval()
    vae = Cosmos3Vae(
        Cosmos3VaeConfig(
            vae_config={
                "base_dim": 4,
                "decoder_base_dim": 4,
                "z_dim": 2,
                "dim_mult": [1, 2],
                "num_res_blocks": 1,
                "temperal_downsample": [False],
                "latents_mean": [0.0, 0.0],
                "latents_std": [1.0, 1.0],
            }
        )
    ).eval()

    def _decode(z, return_dict=True):
        del return_dict
        return SimpleNamespace(sample=torch.zeros(z.shape[0], 3, z.shape[2], 4, 4))

    vae.vae.decode = _decode
    clean = torch.arange(2 * 2 * 4 * 4, dtype=torch.float32).reshape(2, 2, 4, 4)
    action = torch.zeros(4, connector.config.action_dim)
    action[:, :4] = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    modules = {
        "cosmos3_text_encoder": text,
        "cosmos3_mot": mot,
        "cosmos3_flow_connector": connector,
        "cosmos3_action": Cosmos3Action(Cosmos3ActionConfig(hidden_size=64)),
        "cosmos3_vae": vae,
    }
    graph = yaml.safe_load(
        open("configs/seed_omni/Cosmos3/cosmos3_nano/infer/graph_forward_dynamics.yaml", encoding="utf-8")
    )
    model = OmniModel(
        OmniConfig(
            _module_entries={name: {"model_path": name} for name in modules},
            training_graphs={},
            generation_graphs={"forward_dynamics": graph},
            infer_type="forward_dynamics",
        ),
        modules,
    ).eval()
    model.reset()
    generated = model.generate(
        {
            "conversation_list": [
                ConversationItem(type="text", value=torch.tensor([3, 4, 1, 2]), role="user"),
                ConversationItem(
                    type="video",
                    value=clean,
                    role="user",
                    meta={"cosmos3_latent": True, "cosmos3_fps": 30000 / 1001},
                ),
                ConversationItem(
                    type="action",
                    value=action,
                    role="user",
                    meta={
                        DOMAIN_ID_KEY: 2,
                        RAW_ACTION_DIM_KEY: 4,
                        ACTION_FPS_KEY: 12.5,
                        "action_mode": FORWARD_DYNAMICS_ACTION_MODE,
                    },
                ),
            ]
        },
        generation_kwargs={
            "num_inference_steps": 2,
            "guidance_scale": 1.0,
            "seed": 0,
            "negative_prompt": "no",
        },
    )
    assert model.generation_graph.is_done()
    videos = [item for item in generated if item["type"] == "video"]
    actions = [item for item in generated if item["type"] == "action"]
    assert len(videos) == 1 and actions == []
    assert videos[0]["value"].dtype == torch.uint8 and videos[0]["value"].shape[0] == 2
    assert videos[0]["meta"][VIDEO_METADATA_KEY].fps == 30


@pytest.mark.parametrize(("rows", "history", "offset"), [(16, 0, 1), (17, 0, 0), (18, 1, -1)])
def test_forward_dynamics_step_pins_the_observation_and_the_action(
    step_modules: _StepModules, rows: int, history: int, offset: int
) -> None:
    connector, mot, head = step_modules
    clean = torch.randn(2, 5, 4, 4)  # 17 source frames
    action = torch.randn(rows, connector.config.action_dim)
    action[:, 4:] = 9
    prompt = torch.zeros(2, 64)
    conversation = [
        ConversationItem(type="text", value=prompt, role="user"),
        ConversationItem(type="video", value=clean.clone(), role="user", meta={LATENT_KEY: True, FPS_KEY: 30.0}),
        ConversationItem(
            type="action",
            value=action.clone(),
            role="user",
            meta={
                DOMAIN_ID_KEY: 2,
                RAW_ACTION_DIM_KEY: 4,
                ACTION_FPS_KEY: 30.0,
                "action_mode": FORWARD_DYNAMICS_ACTION_MODE,
            },
        ),
    ]
    query = connector.prepare_forward_dynamics_query(
        conversation_list=conversation,
        negative_hidden=prompt,
        generation_kwargs={"num_inference_steps": 2, "seed": 0, "num_history_actions": history},
    )
    assert query["action_start_frame_offset"] == offset
    assert torch.all(query["action_mask"][0] == 1)
    query.update(head.embed(**query))
    query.update(mot.forward_policy(**query))
    query.update(head.read_velocity(**query))
    connector.advance_forward_dynamics(**query)
    state = connector._forward_dynamics_state
    assert state is not None
    torch.testing.assert_close(state.latents[:, :1], clean[:, :1].to(connector.device))
    expected = action.to(connector.device).clone()
    expected[:, 4:] = 0
    torch.testing.assert_close(state.action, expected)


def test_inverse_dynamics_graph_emits_only_the_action():
    torch.manual_seed(0)
    text = Cosmos3TextEncoder(Cosmos3TextEncoderConfig(vocab_size=32, hidden_size=64, generation_marker_ids=[1, 2]))
    text._tokenizer = _Tokenizer()
    text._chat_template = Cosmos3ChatTemplate(text._tokenizer, generation_marker_ids=[1, 2], max_sequence_length=32)
    mot = Cosmos3Mot(
        Cosmos3MotConfig(
            **_TINY_MOT,
            ops_implementation={
                "attn_implementation": "eager",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            },
        )
    ).eval()
    connector = Cosmos3FlowConnector(
        Cosmos3FlowConnectorConfig(hidden_size=64, patch_latent_dim=2, latent_patch_size=1)
    ).eval()
    vae = Cosmos3Vae(
        Cosmos3VaeConfig(
            vae_config={
                "base_dim": 4,
                "decoder_base_dim": 4,
                "z_dim": 2,
                "dim_mult": [1, 2],
                "num_res_blocks": 1,
                "temperal_downsample": [False],
                "latents_mean": [0.0, 0.0],
                "latents_std": [1.0, 1.0],
            }
        )
    ).eval()
    clean = torch.arange(2 * 2 * 4 * 4, dtype=torch.float32).reshape(2, 2, 4, 4)
    modules = {
        "cosmos3_text_encoder": text,
        "cosmos3_mot": mot,
        "cosmos3_flow_connector": connector,
        "cosmos3_action": Cosmos3Action(Cosmos3ActionConfig(hidden_size=64)),
        "cosmos3_vae": vae,
    }
    graph = yaml.safe_load(
        open("configs/seed_omni/Cosmos3/cosmos3_nano/infer/graph_inverse_dynamics.yaml", encoding="utf-8")
    )
    model = OmniModel(
        OmniConfig(
            _module_entries={name: {"model_path": name} for name in modules},
            training_graphs={},
            generation_graphs={"inverse_dynamics": graph},
            infer_type="inverse_dynamics",
        ),
        modules,
    ).eval()
    model.reset()
    generated = model.generate(
        {
            "conversation_list": [
                ConversationItem(type="text", value=torch.tensor([3, 4, 1, 2]), role="user"),
                ConversationItem(
                    type="video",
                    value=clean,
                    role="user",
                    meta={"cosmos3_latent": True, "cosmos3_fps": 30000 / 1001},
                ),
            ]
        },
        generation_kwargs={
            "num_inference_steps": 2,
            "guidance_scale": 1.0,
            "seed": 0,
            "negative_prompt": "no",
            "fps": 29.97,
            "domain_id": 7,
            "raw_action_dim": 4,
            "action_steps": 4,
        },
    )
    assert model.generation_graph.is_done()
    videos = [item for item in generated if item["type"] == "video"]
    actions = [item for item in generated if item["type"] == "action"]
    assert videos == [] and len(actions) == 1
    assert actions[0]["value"].shape == (4, 4)
    assert actions[0]["meta"] == {DOMAIN_ID_KEY: 7, RAW_ACTION_DIM_KEY: 4, ACTION_FPS_KEY: 30000 / 1001}


@pytest.mark.parametrize("name", ["fps", "action_fps"])
@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf"), "15"])
def test_action_rates_reject_invalid_values(name: str, value: object) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        _positive_rate(value, name)


def test_only_explicit_video_output_rates_require_whole_numbers() -> None:
    assert _output_fps({"fps": 15.000000000000002}, 29.97) == 15
    assert _output_fps({"fps": 14.999999999999998}, 29.97) == 15
    with pytest.raises(ValueError, match="positive whole"):
        _output_fps({"fps": 15.5}, 29.97)


@pytest.mark.parametrize("mode", ["wam", "inverse_dynamics"])
@pytest.mark.parametrize(
    ("rows", "history", "supplied", "clean", "offset"),
    [(16, 0, True, 0, 1), (17, 1, True, 1, 0), (17, 0, True, 1, 0), (18, 1, True, 2, -1), (17, 0, False, 0, 1)],
)
def test_policy_query_aligns_action_prefix(
    mode: str, rows: int, history: int, supplied: bool, clean: int, offset: int
) -> None:
    connector = Cosmos3FlowConnector(
        Cosmos3FlowConnectorConfig(hidden_size=64, patch_latent_dim=2, latent_patch_size=1)
    ).eval()
    prompt = torch.zeros(2, 64)
    video = torch.randn(2, 5, 4, 4)  # 17 source frames
    conversation = [
        ConversationItem(type="text", value=prompt, role="user"),
        ConversationItem(type="video", value=video, role="user", meta={LATENT_KEY: True, FPS_KEY: 30000 / 1001}),
    ]
    if supplied:
        action = torch.ones(rows, connector.config.action_dim)
        conversation.append(ConversationItem(type="action", value=action, role="user"))
    prepare = getattr(connector, f"prepare_{mode}_query")
    query = prepare(
        conversation_list=conversation,
        negative_hidden=prompt,
        generation_kwargs={
            "action_steps": rows,
            "num_history_actions": history,
            "fps": 15,
            "action_fps": 12.5,
            "domain_id": 2,
            "raw_action_dim": 4,
            "num_inference_steps": 2,
        },
    )
    assert query["video_fps"] == 30000 / 1001
    assert query["action_fps"] == 12.5
    assert query["action_start_frame_offset"] == offset
    assert torch.equal(query["action_mask"][0][:, 0].bool(), torch.arange(rows) < clean)
    assert torch.all(query["noisy_actions"][0][:clean, :4] == 1)


def test_inverse_dynamics_step_pins_the_clip_and_the_action_history(step_modules: _StepModules) -> None:
    connector, mot, head = step_modules
    clean = torch.randn(2, 2, 4, 4)
    action = torch.randn(4, connector.config.action_dim)
    action[:, 4:] = 9
    prompt = torch.zeros(2, 64)
    conversation = [
        ConversationItem(type="text", value=prompt, role="user"),
        ConversationItem(type="video", value=clean.clone(), role="user", meta={LATENT_KEY: True, FPS_KEY: 5.0}),
        ConversationItem(
            type="action",
            value=action.clone(),
            role="user",
            meta={
                DOMAIN_ID_KEY: 7,
                RAW_ACTION_DIM_KEY: 4,
                ACTION_FPS_KEY: 5.0,
                "action_mode": INVERSE_DYNAMICS_ACTION_MODE,
            },
        ),
    ]
    query = connector.prepare_inverse_dynamics_query(
        conversation_list=conversation,
        negative_hidden=prompt,
        generation_kwargs={"num_inference_steps": 2, "seed": 0, "num_history_actions": 1},
    )
    before = connector._inverse_dynamics_state.action.clone()
    query.update(head.embed(**query))
    query.update(mot.forward_policy(**query))
    query.update(head.read_velocity(**query))
    connector.advance_inverse_dynamics(**query)
    state = connector._inverse_dynamics_state
    assert state is not None
    torch.testing.assert_close(state.latents, clean.to(connector.device))
    expected = action.to(connector.device).clone()
    expected[:, 4:] = 0
    torch.testing.assert_close(state.action[:1], expected[:1])
    assert torch.count_nonzero(state.action[:, 4:]) == 0
    assert torch.count_nonzero(state.action[1:, :4] - before[1:, :4]) > 0


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e50"])
def test_forward_dynamics_checks_only_effective_columns_in_fp32(tmp_path: Path, value: str) -> None:
    path = tmp_path / "action.json"
    path.write_text(f"[[{value}]]", encoding="utf-8")
    kwargs = {"action_path": str(path), "domain_id": 2, "raw_action_dim": 1}
    with pytest.raises(ValueError, match="finite"):
        _forward_dynamics_action(None, kwargs, 2, 15)
    item = ConversationItem(type="action", value=torch.tensor([[float(value), 0]], dtype=torch.float64), role="user")
    with pytest.raises(ValueError, match="finite"):
        _forward_dynamics_action(item, kwargs, 2, 15)
    item.value = item.value.flip(1)
    clean, *_ = _forward_dynamics_action(item, kwargs, 2, 15)
    assert torch.equal(clean, torch.zeros(1, 2))


def test_forward_dynamics_reads_the_action_file(tmp_path):
    connector = Cosmos3FlowConnector(
        Cosmos3FlowConnectorConfig(hidden_size=64, patch_latent_dim=2, latent_patch_size=1)
    ).eval()
    path = tmp_path / "action.json"
    path.write_text("[[1, 2, 3], [4, 5, 6]]", encoding="utf-8")
    clean = torch.zeros(2, 2, 4, 4)
    prompt = torch.zeros(2, 64)
    connector.prepare_forward_dynamics_query(
        conversation_list=[
            ConversationItem(type="text", value=prompt, role="user"),
            ConversationItem(type="video", value=clean, role="user", meta={LATENT_KEY: True, FPS_KEY: 30.0}),
        ],
        negative_hidden=prompt,
        generation_kwargs={
            "num_inference_steps": 1,
            "seed": 0,
            "action_path": str(path),
            "domain_id": 2,
            "raw_action_dim": 3,
            "action_fps": 30,
        },
    )
    state = connector._forward_dynamics_state
    assert state is not None and state.raw_dim == 3 and state.domain_id == 2
    torch.testing.assert_close(state.action[:, :3], torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    assert torch.count_nonzero(state.action[:, 3:]) == 0


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_t2v_graph_handles_independently_placed_modules():
    _run_t2v_graph(torch.float32, torch.float32, mot_device=_accelerator_device())


def _generation_sp_worker(rank, endpoint):
    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=2)
    try:
        for sp_size in (1, 2):
            clear_parallel_state()
            state = _init_parallel_state(
                dp_size=2 // sp_size, dp_shard_size=2 // sp_size, ulysses_size=sp_size, device_type="cpu"
            )
            assert state.sp_size == sp_size
            mot = _modules()["cosmos3_mot"]
            ctx = {
                "hidden_und": torch.randn(3, 64),
                "hidden_gen": torch.randn(8, 64),
                "und_lengths": [3],
                "latent_grids": [(2, 2, 2)],
                "fps": [24.0],
            }
            node = NodeDef.from_endpoint("cosmos3_mot.forward", default_method="generate")

            expected = (
                pytest.raises(NotImplementedError, match="sequence parallelism") if sp_size > 1 else nullcontext()
            )
            with use_parallel_state(state), torch.inference_mode(), expected:
                execute_generation_node(
                    {"cosmos3_mot": mot}, node, ctx, state_name="denoise_step", generation_kwargs={}
                )
            if sp_size == 1:
                assert ctx["hidden_gen"].shape == (8, 64)
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
def test_t2v_generation_refuses_sequence_parallelism():
    spawn_with_rendezvous(_generation_sp_worker, nprocs=2)


def test_decode_records_a_whole_number_rate_and_the_writer_rejects_a_fraction(monkeypatch, tmp_path):
    vae = Cosmos3Vae.__new__(Cosmos3Vae)
    frames = torch.zeros(5, 3, 4, 4, dtype=torch.uint8)
    monkeypatch.setattr(vae, "_pixels_from_latent", lambda latent: frames)
    result = vae.decode_generated(generated_latent=torch.zeros(1), video_fps=24)
    metadata = result["generated"]["meta"][VIDEO_METADATA_KEY]
    assert metadata.fps == 24
    assert metadata.duration == pytest.approx(5 / 24)
    # ``save_video`` imports ``av``. Skip only this check so collection still works without it.
    pytest.importorskip("av")
    from veomni.data.seed_omni.utils.video import save_video

    # ``_begin_denoise`` already rejects 29.97. A caller that reaches the writer
    # with that rate still fails here, before a file is created.
    with pytest.raises(ValueError, match="truncated to 29"):
        save_video(
            str(tmp_path / "generated_video_0.mp4"),
            frames,
            {VIDEO_METADATA_KEY: VideoMetadata(total_num_frames=5, fps=29.97)},
        )
    assert not list(tmp_path.iterdir())
