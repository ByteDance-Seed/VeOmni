# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Gemma 4 image/video training, packed attention and checkpoint layout tests."""

import pytest
import torch
from safetensors.torch import save_file
from torch.utils._pytree import tree_map_only
from transformers.cache_utils import DynamicCache
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config as HFConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration as Reference

from tests.models.tiny_configs import tiny_gemma4_config, tiny_gemma4_text_config
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL
from tests.tools.training_utils import make_eager_ops_config
from veomni.data import MainCollator
from veomni.models import get_model_class
from veomni.models.checkpoint.weights import load_model_weights
from veomni.utils.device import get_device_type


def _on_device(data):
    return tree_map_only(torch.Tensor, lambda tensor: tensor.to(get_device_type()), data)


def _model():
    cfg = tiny_gemma4_config()
    cfg._set_ops_implementation(make_eager_ops_config())
    return get_model_class(cfg)(cfg)


def _sample(kind):
    ids = [2, 5]
    batch = {}
    grid = torch.tensor([[x, y] for y in range(2) for x in range(4)])
    if kind in ("image", "both"):
        ids.extend([123, 120, 120, 124])
        batch.update(
            pixel_values=torch.rand(1, 12, 12), image_position_ids=torch.cat([grid, torch.full((4, 2), -1)])[None]
        )
    if kind in ("video", "both"):
        ids.extend([123, 121, 121, 124, 7, 123, 121, 121, 124])
        batch.update(
            pixel_values_videos=torch.rand(2, 8, 12),
            video_position_ids=grid.repeat(2, 1, 1),
            num_frames_per_video=torch.tensor([2]),
        )
    ids.extend([9, 10, 11])
    ids = torch.tensor([ids])
    types = (ids == 120).long() + 2 * (ids == 121)
    return dict(input_ids=ids, mm_token_type_ids=types, attention_mask=torch.ones_like(ids), **batch)


@pytest.mark.parametrize("kind", ["text", "image", "video", "both"])
def test_gemma4_vlm_parity(kind):
    torch.manual_seed(74)
    cfg = HFConfig.from_dict(tiny_gemma4_config().to_dict())
    cfg._attn_implementation = "eager"
    hf = Reference(cfg).train()
    ours = _model().train()
    ours.load_state_dict(hf.state_dict(), strict=True)
    assert ours.lm_head.weight is ours.model.language_model.embed_tokens.weight
    assert "model.language_model.layers.*.experts.down_proj" in ours.get_parallel_plan().extra_parallel_plan["ep"]
    hf.to(get_device_type())
    ours.to(get_device_type())
    inputs = _on_device(_sample(kind))
    labels = inputs["input_ids"].clone()
    labels[:, :-3] = -100
    ref = hf(**inputs, labels=labels, use_cache=False)
    out = ours(**inputs, labels=labels, use_cache=False)
    torch.testing.assert_close(out.logits, ref.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(out.loss, ref.loss, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    out.loss.backward()
    ref.loss.backward()
    expected = dict(hf.named_parameters())
    for name, weight in ours.named_parameters():
        torch.testing.assert_close(
            weight.grad,
            expected[name].grad,
            atol=EAGER_GRAD_ATOL,
            rtol=EAGER_GRAD_RTOL,
            msg=lambda msg, name=name: f"{name}: {msg}",
        )


def _feature(batch):
    ids = batch["input_ids"]
    return {
        **batch,
        "input_ids": ids[0],
        "attention_mask": batch["attention_mask"][0],
        "mm_token_type_ids": batch["mm_token_type_ids"][0],
        "image_mask": ids[0] == 120,
        "video_mask": ids[0] == 121,
        "labels": ids[0].clone(),
        "position_ids": torch.arange(ids.shape[-1]),
    }


@pytest.mark.parametrize("boundaries", [[0, 2, 4, 8], [0, 2, 4]])
def test_gemma4_visual_mask_packed_rows(boundaries):
    from veomni.models.transformers.gemma4.modeling_gemma4 import _vision_masks

    config = _model().config.text_config
    embeds = torch.zeros(2, 4, config.hidden_size)
    types = torch.ones(2, 4, dtype=torch.long)
    # A visual span touches a sample boundary. Only row 0 splits at 2 in the flat layout.
    positions = torch.tensor([[0, 1, 0, 1], [0, 1, 2, 3] if boundaries[-1] == 8 else [0, 1, 0, 1]])
    masks = _vision_masks(config, embeds, None, None, positions, types, {"cu_seq_lens_q": torch.tensor(boundaries)})
    local = masks["sliding_attention"][:, 0]
    assert local[:, 0, 1].eq(0).all()
    assert local[0, :2, 2:].lt(0).all()
    if boundaries[-1] == 8:
        assert local[1, :2, 2:].eq(0).all()
    else:
        assert local[1, :2, 2:].lt(0).all()
    assert masks["full_attention"][:, 0, 0, 1].lt(0).all()


def test_gemma4_shared_packed_layout_with_2d_mask():
    from veomni.models.transformers.gemma4.modeling_gemma4 import _vision_masks

    config = _model().config.text_config
    devices = ["cpu"] if get_device_type() == "cpu" else ["cpu", get_device_type()]
    for device in devices:
        embeds = torch.zeros(2, 4, config.hidden_size, device=device)
        types = torch.ones(2, 4, dtype=torch.long, device=device)
        positions = torch.tensor([[0, 1, 0, 1], [0, 1, 0, 1]], device=device)
        attention_mask = torch.ones(2, 4, dtype=torch.long, device=device)
        for extra in ({}, {"packed_sequence_slices": ((0, 2), (2, 4))}):
            masks = _vision_masks(
                config,
                embeds,
                attention_mask,
                None,
                positions,
                types,
                {"cu_seq_lens_q": torch.tensor([0, 2, 4], device=device), **extra},
            )
            for key in ("sliding_attention", "full_attention"):
                assert masks[key][:, 0, 2, 0].lt(0).all()
        unpacked = _vision_masks(
            config,
            embeds,
            attention_mask,
            None,
            torch.arange(4, device=device).repeat(2, 1),
            torch.zeros(2, 4, dtype=torch.long, device=device),
            {"cu_seq_lens_q": torch.tensor([0, 4, 8], device=device)},
        )
        assert unpacked["full_attention"][:, 0, 2, 0].eq(0).all()


def test_gemma4_vlm_sharded_eval_missing_media(monkeypatch):
    from types import SimpleNamespace

    from veomni.models.transformers.gemma4 import modeling_gemma4

    model = _model().eval().to(get_device_type())
    data = _on_device(_sample("text"))
    with torch.no_grad():
        reference = model(**data, use_cache=False)
        monkeypatch.setattr(
            modeling_gemma4, "get_parallel_state", lambda: SimpleNamespace(fsdp_enabled=True, sp_enabled=False)
        )
        calls = []
        handle = model.model.vision_tower.register_forward_hook(lambda *args: calls.append(1))
        try:
            out = model(**data, use_cache=False)
        finally:
            handle.remove()
    assert len(calls) == 2
    torch.testing.assert_close(out.logits, reference.logits, atol=0, rtol=0)


def test_gemma4_vlm_packing():
    torch.manual_seed(81)
    model = _model().eval()
    collate = MainCollator(
        data_collate_info=model.get_extra_collate_infos(), metadata_collate_func=model.get_metadata_collate_func()
    )
    model.to(get_device_type())
    items = [_sample(k) for k in ("image", "text", "video", "image")]
    packed = _on_device(collate([_feature(item) for item in items]))
    expected = torch.cat([model(**_on_device(item), use_cache=False).logits for item in items], dim=1)
    packed["pixel_values"].requires_grad_()
    out = model(**packed, use_cache=False)
    torch.testing.assert_close(out.logits, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    out.logits[0, -1].sum().backward()
    assert packed["pixel_values"].grad[0].count_nonzero() == 0
    assert packed["pixel_values"].grad[1].count_nonzero() > 0
    bad = _feature(items[0])
    bad["image_mask"].zero_()
    with pytest.raises(ValueError, match="features and tokens"):
        collate([bad])


@pytest.mark.parametrize("use_cache", [False, True])
def test_gemma4_vlm_generation(use_cache):
    torch.manual_seed(82)
    model = _model().eval().to(get_device_type())
    data = _on_device(_sample("image"))
    with torch.no_grad():
        gen = model.generate(**data, max_new_tokens=2, do_sample=False, eos_token_id=None, use_cache=use_cache)
        for _ in range(2):
            last = model(**data, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            data["input_ids"] = torch.cat([data["input_ids"], last], dim=1)
            data["mm_token_type_ids"] = torch.nn.functional.pad(data["mm_token_type_ids"], (0, 1))
            data["attention_mask"] = torch.ones_like(data["input_ids"])
        torch.testing.assert_close(gen, data["input_ids"])


def test_gemma4_vlm_frozen_tower_and_metadata():
    torch.manual_seed(11)
    model = _model().train().to(get_device_type())
    model.model.vision_tower.requires_grad_(False)
    model.activation_checkpointing_enable({"use_reentrant": False})
    data = _sample("both")
    ids = data["input_ids"]
    batch = _feature(data)
    collate = MainCollator(
        data_collate_info=model.get_extra_collate_infos(), metadata_collate_func=model.get_metadata_collate_func()
    )
    packed = _on_device(collate([batch]))
    assert isinstance(packed["multimodal_metadata"]["image"], dict)
    fast = model(**packed, use_cache=False)
    packed.pop("multimodal_metadata")
    direct = model(**packed, use_cache=False)
    torch.testing.assert_close(fast.logits, direct.logits, atol=0, rtol=0)
    fast.loss.backward()
    assert all(p.grad is None for p in model.model.vision_tower.parameters())
    assert model.model.embed_vision.embedding_projection.weight.grad.count_nonzero() > 0
    assert ids.shape[1] == fast.logits.shape[1]


@pytest.mark.parametrize("kind", ["image", "video"])
def test_gemma4_missing_media(kind):
    model = _model().eval().to(get_device_type())
    data = _on_device(_sample(kind))
    data.pop("pixel_values" if kind == "image" else "pixel_values_videos")
    with pytest.raises(ValueError, match=f"Missing {kind} pixels"):
        model(**data, use_cache=False)


def test_gemma4_misaligned_image_spans():
    model = _model()
    collate = MainCollator(
        data_collate_info=model.get_extra_collate_infos(), metadata_collate_func=model.get_metadata_collate_func()
    )
    first, second = [_feature(_sample("image")) for _ in range(2)]
    # Four tokens in total, but the second sample would receive a patch from the first.
    first["image_mask"][4] = False
    second["image_mask"][5] = True
    with pytest.raises(ValueError, match="features and tokens"):
        collate([first, second])


@torch.no_grad()
def test_gemma4_static_visual_prefill():
    torch.manual_seed(82)
    model = _model().eval().to(get_device_type())
    data = _on_device(_sample("image"))
    args = dict(max_new_tokens=3, do_sample=False, eos_token_id=None, return_dict_in_generate=True, output_logits=True)
    dynamic = model.generate(**data, **args, cache_implementation="dynamic")
    static = model.generate(**data, **args, cache_implementation="static")
    torch.testing.assert_close(static.logits, dynamic.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)


def test_gemma4_media_rejects_4d_attention_mask():
    model = _model().eval().to(get_device_type())
    data = _on_device(_sample("image"))
    length = data["input_ids"].shape[1]
    data["attention_mask"] = torch.ones(1, 1, length, length, device=get_device_type())
    with pytest.raises(ValueError, match="2D attention_mask"):
        model(**data, use_cache=False)


@torch.no_grad()
def test_gemma4_visual_prefill_after_cached_prefix():
    torch.manual_seed(82)
    model = _model().eval().to(get_device_type())
    data = _on_device(_sample("image"))
    ids = data["input_ids"]
    full = model(**data, use_cache=False)
    split = 2
    prefix, rest = ids[:, :split], ids[:, split:]
    prefix_types = torch.zeros_like(prefix)
    current_types = data["mm_token_type_ids"][:, split:]
    full_types = torch.cat([prefix_types, current_types], dim=1)
    for attention_mask, mm_token_type_ids in (
        (None, current_types),
        (torch.ones_like(ids), current_types),
        (None, full_types),
    ):
        cache = DynamicCache(config=model.config)
        model(input_ids=prefix, cache=cache, use_cache=True)
        kwargs = dict(
            input_ids=rest,
            mm_token_type_ids=mm_token_type_ids,
            pixel_values=data["pixel_values"],
            image_position_ids=data["image_position_ids"],
            cache=cache,
            use_cache=True,
        )
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        cached = model(**kwargs)
        torch.testing.assert_close(cached.logits, full.logits[:, split:], atol=EAGER_ATOL, rtol=EAGER_RTOL)
    cache = DynamicCache(config=model.config)
    model(input_ids=prefix, cache=cache, use_cache=True)
    with pytest.raises(ValueError, match="mm_token_type_ids"):
        model(
            input_ids=rest,
            mm_token_type_ids=torch.zeros(1, 3, dtype=torch.long, device=get_device_type()),
            pixel_values=data["pixel_values"],
            image_position_ids=data["image_position_ids"],
            cache=cache,
            use_cache=True,
        )


@torch.no_grad()
def test_gemma4_visual_prefill_after_sliding_window_cache():
    torch.manual_seed(82)
    model = _model().eval().to(get_device_type())
    data = _on_device(_sample("image"))
    prefix = torch.tensor([[2, 5, 6, 7, 8, 9, 10, 11, 12, 13]], device=get_device_type())
    ids = torch.cat([prefix, data["input_ids"]], dim=1)
    types = torch.cat([torch.zeros_like(prefix), data["mm_token_type_ids"]], dim=1)
    mask = torch.ones_like(ids)
    full = model(
        input_ids=ids,
        attention_mask=mask,
        mm_token_type_ids=types,
        pixel_values=data["pixel_values"],
        image_position_ids=data["image_position_ids"],
        use_cache=False,
    )
    cache = DynamicCache(config=model.config)
    model(input_ids=prefix, cache=cache, use_cache=True)
    current = {key: value for key, value in data.items() if key != "attention_mask"}
    cached = model(**current, attention_mask=mask, cache=cache, use_cache=True)
    torch.testing.assert_close(cached.logits, full.logits[:, prefix.shape[1] :], atol=EAGER_ATOL, rtol=EAGER_RTOL)


@torch.no_grad()
def test_gemma4_generate_accepts_explicit_masks():
    torch.manual_seed(82)
    model = _model().eval().to(get_device_type())
    data = _on_device(_sample("image"))
    explicit = dict(data)
    explicit["image_mask"] = data["input_ids"] == model.config.image_token_id
    explicit["video_mask"] = data["input_ids"] == model.config.video_token_id
    args = dict(max_new_tokens=2, do_sample=False, eos_token_id=None)
    expected = model.generate(**data, **args)
    actual = model.generate(**explicit, **args)
    torch.testing.assert_close(actual, expected)


def test_gemma4_composite_config_nested_overrides():
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4Config as VGemma4Config
    from veomni.models.transformers.gemma4.configuration_gemma4 import derive_layer_types

    payload = tiny_gemma4_config().to_dict()
    payload["text_config"] = {**payload["text_config"], "use_bidirectional_attention": "all"}
    saved = VGemma4Config.from_dict(payload).to_dict()
    causal = VGemma4Config.from_dict(saved, text_config={"use_bidirectional_attention": None})
    assert causal.text_config.use_bidirectional_attention is None
    assert getattr(causal.text_config, "is_causal", True) is True

    payload["text_config"] = tiny_gemma4_text_config(layer_types=derive_layer_types(30)).to_dict()
    small = VGemma4Config.from_dict(payload, text_config={"num_hidden_layers": 6})
    assert small.text_config.num_hidden_layers == 6
    assert small.text_config.layer_types == derive_layer_types(6)
    assert small.text_config.per_layer_config[5].head_dim == 32
    explicit = VGemma4Config.from_dict(payload, text_config={"num_hidden_layers": 6, "per_layer_config": {}})
    assert explicit.text_config.layer_types == derive_layer_types(6)
    assert [explicit.text_config.per_layer_config[i].head_dim for i in range(6)] == [16] * 6


@pytest.mark.parametrize("kind", ["image", "video"])
def test_gemma4_direct_inference_misaligned_spans(kind):
    device = get_device_type()
    model = _model().eval().to(device)
    token_id = getattr(model.config, kind + "_token_id")
    ids = torch.tensor([[2, token_id, token_id, 5, token_id, 6, 7, 8]], device=device)
    positions = torch.full((2, 8, 2), -1, device=device)
    positions[0, :4] = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=device)
    positions[1, :] = torch.tensor([[x, y] for y in range(2) for x in range(4)], device=device)
    pixels = torch.rand(2, 8, 12, device=device)
    if kind == "image":
        kwargs = dict(pixel_values=pixels, image_position_ids=positions)
    else:
        kwargs = dict(
            pixel_values_videos=pixels,
            video_position_ids=positions,
            num_frames_per_video=torch.tensor([2], device=device),
        )
    with pytest.raises(ValueError, match="per image or frame"):
        model(input_ids=ids, use_cache=False, **kwargs)


def _collated_video_feature():
    grid = torch.tensor([[x, y] for y in range(2) for x in range(4)])
    ids = torch.tensor([[2, 5, 123, 121, 121, 124, 9, 10, 11]])
    batch = dict(
        input_ids=ids,
        mm_token_type_ids=(ids == 120).long() + 2 * (ids == 121),
        attention_mask=torch.ones_like(ids),
        pixel_values_videos=torch.rand(1, 8, 12),
        video_position_ids=grid[None],
        num_frames_per_video=torch.tensor([1]),
    )
    return _feature(batch)


def test_gemma4_video_frame_counts_collator():
    model = _model()
    collate = MainCollator(
        data_collate_info=model.get_extra_collate_infos(), metadata_collate_func=model.get_metadata_collate_func()
    )
    collate([_collated_video_feature()])
    with pytest.raises(ValueError, match="Video frame counts"):
        collate([{**_collated_video_feature(), "num_frames_per_video": torch.tensor([1, 1])}])
    with pytest.raises(ValueError, match="positive"):
        collate([{**_collated_video_feature(), "num_frames_per_video": torch.tensor([-1, 3])}])
    with pytest.raises(ValueError, match="positive"):
        collate([{**_collated_video_feature(), "num_frames_per_video": torch.tensor([0, 1])}])
    two_frames = _feature(_sample("video"))
    with pytest.raises(ValueError, match="positive"):
        collate([{**two_frames, "num_frames_per_video": torch.tensor([2, 0])}])


def test_gemma4_video_frame_counts_validated():
    device = get_device_type()
    model = _model().eval().to(device)
    video_id = model.config.video_token_id
    ids = torch.tensor([[2, 123, video_id, video_id, 124, 7, 8, 9]], device=device)
    grid = torch.tensor([[x, y] for y in range(2) for x in range(4)], device=device)
    positions = grid[None]
    pixels = torch.rand(1, 8, 12, device=device)
    ok = dict(
        input_ids=ids,
        pixel_values_videos=pixels,
        video_position_ids=positions,
        num_frames_per_video=torch.tensor([1], device=device),
    )
    out = model(**ok, use_cache=False)
    assert torch.isfinite(out.logits).all()
    bad = dict(ok, num_frames_per_video=torch.tensor([1, 1], device=device))
    with pytest.raises(ValueError, match="Video frame counts"):
        model(**bad, use_cache=False)
    with pytest.raises(ValueError, match="Video frame counts"):
        model._expand_inputs_for_generation(expand_size=2, **bad)
    two_frames = dict(
        input_ids=torch.tensor([[2, 123, video_id, video_id, 124, 7, 123, video_id, video_id, 124, 9]], device=device),
        pixel_values_videos=torch.rand(2, 8, 12, device=device),
        video_position_ids=grid.repeat(2, 1, 1),
        num_frames_per_video=torch.tensor([2], device=device),
    )
    assert torch.isfinite(model(**two_frames, use_cache=False).logits).all()
    trailing = dict(two_frames, num_frames_per_video=torch.tensor([2, 0], device=device))
    with pytest.raises(ValueError, match="positive"):
        model(**trailing, use_cache=False)
    with pytest.raises(ValueError, match="positive"):
        model._expand_inputs_for_generation(expand_size=2, **trailing)


def test_gemma4_visual_spans_preserve_batch_boundaries():
    from veomni.models.transformers.gemma4.modeling_gemma4 import collate_gemma4_metadata

    device = get_device_type()
    model = _model().eval().to(device)
    image_id = model.config.image_token_id
    grid = torch.tensor([[x, y] for y in range(2) for x in range(4)])
    positions = grid[None].repeat(2, 1, 1)
    pixels = torch.rand(2, 8, 12)
    mask = torch.tensor([[0, 1, 1], [1, 1, 0]], dtype=torch.bool)
    batch = dict(pixel_values=pixels, image_position_ids=positions, image_mask=mask)
    collate_gemma4_metadata(batch, None, kernel_size=model.config.vision_config.pooling_kernel_size)
    assert batch["multimodal_metadata"]["image"]["locations"].tolist() == [1, 2, 3, 4]
    ids = torch.tensor([[2, image_id, image_id], [image_id, image_id, 5]], device=device)
    out = model(
        input_ids=ids,
        image_mask=mask.to(device),
        pixel_values=pixels.to(device),
        image_position_ids=positions.to(device),
        attention_mask=torch.ones_like(ids),
        use_cache=False,
    )
    assert torch.isfinite(out.logits).all()


def test_gemma4_vlm_router_logits_captured():
    model = _model().eval().to(get_device_type())
    data = _on_device(_sample("text"))
    out = model(**data, output_router_logits=True, use_cache=False)
    assert out.router_logits is not None
    assert len(out.router_logits) > 0
    assert model(**data, use_cache=False).router_logits is None


@pytest.mark.parametrize("softcap", [30.0, None])
def test_gemma4_vlm_return_log_probs(softcap):
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4Config as VGemma4Config

    payload = tiny_gemma4_config().to_dict()
    payload["text_config"] = {**payload["text_config"], "final_logit_softcapping": softcap}
    config = VGemma4Config.from_dict(payload)
    config._set_ops_implementation(make_eager_ops_config())
    model = get_model_class(config)(config).eval().to(get_device_type())
    data = _on_device(_sample("text"))
    labels = data["input_ids"].clone()
    out = model(**data, labels=labels, return_log_probs=True, use_cache=False)
    assert out.fused_linear_aux is not None
    assert out.fused_linear_aux.log_probs.shape == labels.shape
    assert torch.isfinite(out.fused_linear_aux.log_probs).all()
    plain = model(**data, labels=labels, use_cache=False)
    assert plain.fused_linear_aux is None
    assert plain.logits is not None


def test_gemma4_visual_attention_without_sliding_layers():
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4Config as VGemma4Config

    payload = tiny_gemma4_config().to_dict()
    text = tiny_gemma4_text_config(layer_types=["full_attention"]).to_dict()
    text["use_bidirectional_attention"] = "vision"
    payload["text_config"] = text
    config = VGemma4Config.from_dict(payload)
    config._set_ops_implementation(make_eager_ops_config())
    model = get_model_class(config)(config).eval().to(get_device_type())
    out = model(**_on_device(_sample("image")), use_cache=False)
    assert torch.isfinite(out.logits).all()


def test_gemma4_visual_attention_sdpa_materializes_sliding_mask():
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4Config as VGemma4Config

    payload = tiny_gemma4_config().to_dict()
    payload["text_config"] = {**payload["text_config"], "sliding_window": 32}
    config = VGemma4Config.from_dict(payload)
    config._set_ops_implementation(make_eager_ops_config(attn_implementation="sdpa"))
    for tower in (config, config.text_config):
        tower.ops_config.attn_implementation = "sdpa"
        tower._attn_implementation = "sdpa"
    model = get_model_class(config)(config).eval().to(get_device_type())
    out = model(**_on_device(_sample("image")), use_cache=False)
    assert torch.isfinite(out.logits).all()


def test_gemma4_media_beam_order():
    model = _model().eval().to(get_device_type())
    ids = torch.tensor([[120, 120, 5, 120, 120, 5], [121, 121, 5, 121, 121, 5], [120, 120, 5, 121, 121, 5]])
    rows = torch.arange(3)
    batch = _on_device(
        dict(
            input_ids=ids,
            pixel_values=rows,
            image_position_ids=rows,
            pixel_values_videos=rows,
            video_position_ids=rows,
            num_frames_per_video=torch.tensor([2, 1]),
        )
    )
    expanded_ids, data = model._expand_inputs_for_generation(expand_size=2, **batch)
    torch.testing.assert_close(expanded_ids.cpu(), ids.repeat_interleave(2, dim=0))
    for key in ("pixel_values", "image_position_ids", "pixel_values_videos", "video_position_ids"):
        assert data[key].tolist() == [0, 1, 0, 1, 2, 2]
    assert data["num_frames_per_video"].tolist() == [2, 2, 1, 1]


def test_gemma4_transform(monkeypatch):
    from types import SimpleNamespace

    from veomni.data import build_data_transform, data_transform

    class Tokenizer:
        bos_token_id, sot_token, eot_token = 2, "<turn>", "!"

        def encode(self, text, **kwargs):
            return [ord(c) for c in text]

    values = _sample("image")
    media = {k: values[k] for k in ("pixel_values", "image_position_ids")}
    monkeypatch.setattr(data_transform, "_prepare_vlm_media_inputs", lambda *a, **kw: (media, {}, None))
    processor = SimpleNamespace(
        tokenizer=Tokenizer(), image_token_id=120, video_token_id=121, replace_image_token=lambda inputs, i: "xx"
    )
    model = _model()
    fn = build_data_transform("gemma4", processor=processor, position_id_func=model.get_position_id_func())
    messages = [
        {"role": "system", "content": "instruction", "loss_mask": 1},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "color?"}]},
        {"role": "assistant", "content": "skip", "loss_mask": 0},
        {"role": "user", "content": "again", "loss_mask": 1},
        {"role": "assistant", "content": "red"},
    ]
    sample = {"messages": messages, "images": ["one"]}
    feature = fn(sample)[0]
    assert feature["image_mask"].sum() == 2
    labels = feature["labels"]
    assert labels[labels != -100].tolist() == [ord(c) for c in "red!"]
    assert fn(sample, max_seq_len=3) == []
    with pytest.raises(ValueError, match="Missing"):
        fn(dict(messages=messages, images=[]))

    indexed = [
        {"from": "system", "value": "instruction"},
        {"from": "human", "value": "<image> color?"},
        {"from": "gpt", "value": "skip", "loss_mask": 0},
        {"from": "human", "value": "again"},
        {"from": "gpt", "value": "red"},
    ]
    indexed_feature = fn({"conversations": indexed, "images": ["one"]}, source_name="sharegpt4v_sft")[0]
    indexed_labels = indexed_feature["labels"]
    assert indexed_labels[indexed_labels != -100].tolist() == [ord(c) for c in "red!"]


def test_gemma4_vlm_composite_checkpoint_load(tmp_path):
    """Load a composite checkpoint with tied lm_head omitted, as in the HF index."""
    torch.manual_seed(74)
    cfg = HFConfig.from_dict(tiny_gemma4_config().to_dict())
    cfg._attn_implementation = "eager"
    hf = Reference(cfg)
    state = {key: value.detach().clone() for key, value in hf.state_dict().items()}
    state.pop("lm_head.weight")
    hf.config.save_pretrained(tmp_path)
    save_file(state, tmp_path / "model.safetensors")
    ours = _model()
    load_model_weights(ours, str(tmp_path), init_device="cpu")
    loaded = ours.state_dict()
    assert set(state) <= set(loaded)
    for key, value in state.items():
        torch.testing.assert_close(loaded[key], value, atol=0, rtol=0)
    assert ours.lm_head.weight is ours.model.language_model.embed_tokens.weight
    torch.testing.assert_close(ours.lm_head.weight, state["model.language_model.embed_tokens.weight"], atol=0, rtol=0)
