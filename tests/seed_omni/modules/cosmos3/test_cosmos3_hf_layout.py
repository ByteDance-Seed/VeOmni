"""CPU tests against a miniature release tree, independent of the layout's key map."""

import json
import sys
from pathlib import Path

import pytest
import torch
from diffusers import AutoencoderKLWan
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.cosmos3 import hf_layout as hf_layout_module
from veomni.models.seed_omni.modules.cosmos3.flow_connector.modeling import Cosmos3FlowConnector
from veomni.models.seed_omni.modules.cosmos3.hf_layout import ACTION, COSMOS3_HF_LAYOUT, FLOW, MOT, TEXT, VAE
from veomni.models.seed_omni.modules.cosmos3.mot.modeling import Cosmos3Mot
from veomni.models.seed_omni.processing_omni import OmniProcessor
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.seed_omni.utils.convert_registry import convert_checkpoint
from veomni.models.seed_omni.utils.hf_layout import (
    OMNI_HF_LAYOUT_DETECTORS,
    read_hf_source,
    resolve_omni_checkpoint_root,
    save_hf_source_checkpoint,
)

from .test_cosmos3 import TINY_MOT, _clip_item, _modules


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _release(root: Path, indexed=True):
    tr = root / "transformer"
    tr.mkdir(parents=True)
    # Older component-only downloads don't include the pipeline config at the root.
    if indexed:
        _json(root / "config.json", {"model_type": "cosmos3_omni"})
    config = dict(
        TINY_MOT,
        model_type="qwen3_vl_text",
        vocab_size=128,
        latent_patch_size=2,
        patch_latent_dim=8,
        qk_norm_for_diffusion=True,
        dtype="bfloat16",
    )
    config["rope_scaling"] = {"mrope_section": list(config.pop("mrope_section")), "mrope_interleaved": True}
    _json(tr / "config.json", config)
    vocab = {"<unk>": 0, "<|im_end|>": 1, "<|vision_start|>": 2}
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")), unk_token="<unk>", eos_token="<|im_end|>"
    )
    tok.save_pretrained(root / "text_tokenizer")
    modules = _modules(with_action=True)
    expected = {
        name: mod.to(torch.float32 if name == ACTION else torch.bfloat16).state_dict() for name, mod in modules.items()
    }
    tensors = {k: v for state in expected.values() for k, v in state.items()}
    tensors["blocks.0.unused.weight"] = torch.arange(4)
    # Deliberately use the same basename in both component directories.
    filename = "diffusion_pytorch_model.safetensors"
    if indexed:
        second = {k: tensors.pop(k) for k in list(tensors)[::2]}
        save_file(second, tr / "second.safetensors")
        weight_map = {**dict.fromkeys(second, "second.safetensors"), **dict.fromkeys(tensors, filename)}
        _json(tr / "diffusion_pytorch_model.safetensors.index.json", {"weight_map": weight_map})
    save_file(tensors, tr / filename)
    vae = AutoencoderKLWan(base_dim=4, z_dim=2, dim_mult=[1, 2], num_res_blocks=1, temperal_downsample=[False])
    vae.save_pretrained(root / "vae")
    expected[VAE] = {f"vae.{k}": v for k, v in vae.state_dict().items()}
    return expected


def _load(root):
    return OmniModel.from_pretrained(str(root), dtype="auto", attn_implementation="eager")


def _assert_weights(model, expected):
    assert set(model.modules_dict) == set(expected) == {TEXT, VAE, MOT, FLOW, ACTION}
    for name, ref in expected.items():
        actual = model.modules_dict[name].state_dict()
        assert actual.keys() == ref.keys()
        for key in ref:
            torch.testing.assert_close(actual[key], ref[key], rtol=0, atol=0)
    text = model.modules_dict[TEXT]
    assert text.config.generation_marker_ids == [1, 2]
    assert text._tokenizer.convert_tokens_to_ids("<|vision_start|>") == 2
    assert model.config.train_type == "online_training"
    assert model.config.infer_type == "t2v"
    assert set(model.config.generation_graphs) == {"t2v", "wam", "forward_dynamics", "inverse_dynamics"}


def test_release_action_config_overrides_sampling_width_and_projection_domains() -> None:
    config = PretrainedConfig(
        transformer={"hidden_size": 128, "action_dim": 12, "num_embodiment_domains": 3},
        module_dtypes={FLOW: "bfloat16", ACTION: "float32"},
        scheduler=None,
    )
    action = COSMOS3_HF_LAYOUT.modules[ACTION].config_for(config)
    flow = COSMOS3_HF_LAYOUT.modules[FLOW].config_for(config)
    assert action.hidden_size == 128
    assert action.action_dim == flow.action_dim == 12
    assert action.num_embodiment_domains == 3
    assert not hasattr(flow, "num_embodiment_domains")


@pytest.mark.parametrize("indexed", [False, True])
def test_load_and_convert_match_release(tmp_path, indexed):
    root = tmp_path / "release"
    expected = _release(root, indexed)
    assert resolve_omni_checkpoint_root(root) == resolve_omni_checkpoint_root(root / "transformer")
    _assert_weights(_load(root), expected)
    split = tmp_path / "split"
    convert_checkpoint(str(root / "transformer" if indexed else root), str(split), attn_implementation="eager")
    _assert_weights(_load(split), expected)


@pytest.mark.parametrize("export_action", [False, True], ids=["carry-action", "update-action"])
def test_export_reloads_updated_weights_and_preserves_unused_tensors(tmp_path: Path, export_action: bool) -> None:
    root = tmp_path / "release"
    expected = _release(root, indexed=True)
    (root / "scheduler").mkdir()
    _json(root / "scheduler/scheduler_config.json", {"shift": 3})
    index_file = root / "model.safetensors.index.json"
    # Some full releases also expose a root index referring into the component directories.
    component_index = root / "transformer/diffusion_pytorch_model.safetensors.index.json"
    weight_map = json.loads(component_index.read_text())["weight_map"]
    _json(index_file, {"weight_map": {k: "transformer/" + v for k, v in weight_map.items()}})
    model = _load(root)
    connector = model.modules_dict[FLOW]
    action = model.modules_dict[ACTION]
    assert connector.config.scheduler_config == {"shift": 3}
    with torch.no_grad():
        connector.proj_in.bias.add_(1)
        for parameter in action.parameters():
            parameter.add_(1)
    expected[FLOW]["proj_in.bias"] = connector.proj_in.bias.detach().clone()
    live = {FLOW: (connector, None)}
    if export_action:
        live[ACTION] = (action, None)
        expected[ACTION] = {key: value.clone() for key, value in action.state_dict().items()}
    out = tmp_path / "exported"
    source = read_hf_source(resolve_omni_checkpoint_root(root / "transformer"))
    save_hf_source_checkpoint(source, live, str(out))
    assert (out / index_file.name).read_bytes() == index_file.read_bytes()
    scheduler = "scheduler/scheduler_config.json"
    assert (out / scheduler).read_bytes() == (root / scheduler).read_bytes()
    index = json.loads((out / "transformer/diffusion_pytorch_model.safetensors.index.json").read_text())
    key = "blocks.0.unused.weight"
    assert torch.equal(load_file(out / "transformer" / index["weight_map"][key])[key], torch.arange(4))
    _assert_weights(_load(out), expected)


def test_split_checkpoint_load_rebuilds_frequency_buffers(tmp_path):
    """A converted split loads through HF ``from_pretrained``, which replaces non-persistent buffers."""
    root = tmp_path / "release"
    _release(root, indexed=True)
    split = tmp_path / "split"
    convert_checkpoint(str(root / "transformer"), str(split), attn_implementation="eager")
    model = _load(split)
    mot = model.modules_dict[MOT]
    flow = model.modules_dict[FLOW]
    dtype = next(mot.parameters()).dtype
    reference_mot = Cosmos3Mot(mot.config).to(dtype=dtype).eval()
    reference_flow = Cosmos3FlowConnector(flow.config).to(dtype=dtype).eval()
    reference_mot.load_state_dict(mot.state_dict())
    reference_flow.load_state_dict(flow.state_dict())

    assert mot.rotary_emb.inv_freq.dtype == torch.float32
    assert flow.time_embedder._timestep_frequencies.dtype == torch.float32
    torch.testing.assert_close(mot.rotary_emb.inv_freq, reference_mot.rotary_emb.inv_freq, rtol=0, atol=0)
    torch.testing.assert_close(
        flow.time_embedder._timestep_frequencies,
        reference_flow.time_embedder._timestep_frequencies,
        rtol=0,
        atol=0,
    )
    position_ids = torch.tensor([[16000.0, 1.0], [0.0, 2.0], [1.0, 3.0]])
    timesteps = torch.tensor([0.0, 0.5, 1.0])
    with torch.inference_mode():
        loaded_cos, loaded_sin = mot.rotary_emb(position_ids)
        reference_cos, reference_sin = reference_mot.rotary_emb(position_ids)
        torch.testing.assert_close(loaded_cos, reference_cos, rtol=0, atol=0)
        torch.testing.assert_close(loaded_sin, reference_sin, rtol=0, atol=0)
        torch.testing.assert_close(
            flow.time_embedder(timesteps), reference_flow.time_embedder(timesteps), rtol=0, atol=0
        )


def test_missing_scheduler_config_names_the_fallback(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(hf_layout_module.logger, "warning_once", lambda *args, **kwargs: warnings.append(args[0]))
    missing = tmp_path / "missing"
    _release(missing, indexed=False)
    loaded = _load(missing)
    assert loaded.modules_dict[FLOW].config.scheduler_config is None
    assert any("scheduler/scheduler_config.json" in message and "in-code UniPC" in message for message in warnings)

    # The weight-free view is cached per source, so the file has to be present on the first read.
    warnings.clear()
    present = tmp_path / "present"
    _release(present, indexed=False)
    (present / "scheduler").mkdir()
    _json(present / "scheduler/scheduler_config.json", {"shift": 3})
    loaded = _load(present)
    assert not any("scheduler/scheduler_config.json" in message for message in warnings)
    assert loaded.modules_dict[FLOW].config.scheduler_config == {"shift": 3}


@pytest.mark.parametrize("module,key", [(FLOW, "proj_in.bias"), (ACTION, "action_proj_in.fc.weight")])
def test_missing_tensor_rejected_before_training(tmp_path: Path, module: str, key: str) -> None:
    root = tmp_path / "release"
    _release(root, indexed=False)
    path = root / "transformer/diffusion_pytorch_model.safetensors"
    tensors = load_file(path)
    del tensors[key]
    save_file(tensors, path)
    with pytest.raises(ValueError, match=f"{module} weight mismatch: missing=") as exc:
        _load(root)
    assert key in str(exc.value)


@pytest.mark.parametrize(
    "recipe,scenario,expected",
    [
        ("t2v/train/online/base.yaml", None, {TEXT, MOT, VAE, FLOW}),
        ("t2v/train/offline_embedding/base.yaml", None, {VAE}),
        ("t2v/train/offline_training/base.yaml", None, {TEXT, MOT, VAE, FLOW}),
        ("action/train/droid.yaml", None, {TEXT, MOT, VAE, FLOW, ACTION}),
        ("t2v/infer/base.yaml", "t2v", {TEXT, MOT, VAE, FLOW}),
        ("action/infer/base.yaml", "wam", {TEXT, MOT, VAE, FLOW, ACTION}),
        ("action/infer/base.yaml", "forward_dynamics", {TEXT, MOT, VAE, FLOW, ACTION}),
        ("action/infer/base.yaml", "inverse_dynamics", {TEXT, MOT, VAE, FLOW, ACTION}),
    ],
)
def test_recipe_resolves_direct_checkpoint(
    recipe: str, scenario: str | None, expected: set[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from veomni.arguments.omni_arguments_types import OmniArguments, build_omni_model_runtime_args
    from veomni.arguments.omni_parser import parse_omni_args

    monkeypatch.chdir(Path(__file__).resolve().parents[4])
    root = tmp_path / "release"
    _release(root)
    argv = ["omni", f"configs/seed_omni/Cosmos3/cosmos3_nano/{recipe}", "--model.model_path", str(root)]
    if scenario in ("forward_dynamics", "inverse_dynamics"):
        argv += ["--model.model_config.infer_type", scenario]
    if scenario == "forward_dynamics":
        argv += ["--model.model_config.modules.cosmos3_vae.processor_config.max_frames", "61"]
    monkeypatch.setattr(sys, "argv", argv)
    args = parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
    runtime = build_omni_model_runtime_args(args, for_inference=scenario is not None)
    assert read_hf_source(runtime.seed_omni_model_path).model_type == "cosmos3_omni"
    assert set(runtime.modules) == expected
    if scenario is None:
        for name, module in runtime.modules.items():
            assert module.accelerator.gradient_checkpointing.enable == (name == MOT), name
    if scenario != "t2v":
        vae = runtime.modules[VAE]
        assert vae.processor_config["sample_fps"] == (15 if ACTION in expected else 5)
        assert vae.processor_config.keys().isdisjoint(vae.model_config or {})
        # Exercise the same worker construction as training and inference, including the FD CLI override.
        processor = OmniProcessor.from_config(runtime.to_hf_config(), checkpoint_root=runtime.resolved_model_path)
        frames = 65 if scenario is not None else 33
        clip = _clip_item(frames, 32, 32, fps=15.0)
        prompt = ConversationItem(type="text", value=torch.tensor([1, 2]), role="user")
        processor.preprocess_batch({"conversation_list": [[prompt, clip]]}, inference=scenario is not None)
        if scenario is not None:
            assert clip.value.shape[1] == (61 if scenario == "forward_dynamics" else 17)
        else:
            assert clip.value.shape[1] == (33 if ACTION in expected else 9)
    if scenario is not None:
        assert runtime.infer_type == scenario
        assert args.data.train_path == ""
        for module in runtime.modules.values():
            assert module.accelerator.fsdp_config.fsdp_mode == "eager"
            assert not module.accelerator.gradient_checkpointing.enable
        if ACTION in expected:
            assert runtime.generation_kwargs["action_fps"] == 15


def test_cosmos3_detection_is_registered_not_hardcoded():
    assert "cosmos3_omni" in OMNI_HF_LAYOUT_DETECTORS.valid_keys()


def test_plain_qwen_text_is_not_a_cosmos3_release(tmp_path):
    tr = tmp_path / "transformer"
    tr.mkdir()
    (tmp_path / "vae").mkdir()
    _json(tmp_path / "vae/config.json", {})
    _json(tr / "config.json", {"model_type": "qwen3_vl_text"})
    assert resolve_omni_checkpoint_root(tmp_path) == tmp_path
    with pytest.raises(ValueError, match="no SeedOmni HF layout"):
        resolve_omni_checkpoint_root(tr)
