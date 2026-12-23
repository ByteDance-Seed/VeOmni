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

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.tiny_configs import tiny_gemma4_config, tiny_gemma4_text_config
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL
from tests.tools.common_utils import ieee_fp32_matmul
from tests.tools.training_utils import make_eager_ops_config
from veomni.data import MainCollator
from veomni.models import get_model_class
from veomni.models.checkpoint.weights import load_model_weights
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type


_CPU = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture(autouse=True)
def _exact_fp32_matmul():
    """Keep fp32 HF parity tests on IEEE matmuls when the host enables TF32."""
    if not IS_CUDA_AVAILABLE:
        yield
        return
    with ieee_fp32_matmul():
        yield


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


def test_gemma4_vlm_bf16_layer_scalar_keeps_hidden_dtype():
    """FSDP2 BF16 mixed precision leaves the persistent layer_scalar buffer in fp32."""
    torch.manual_seed(75)
    model = _model().eval().to(get_device_type())
    model.to(torch.bfloat16)
    for layer in model.model.language_model.layers:
        layer.layer_scalar = layer.layer_scalar.float()
    inputs = _on_device(_sample("image"))
    labels = inputs["input_ids"].clone()
    labels[:, :-3] = -100
    out = model(**inputs, labels=labels, use_cache=False)
    assert torch.isfinite(out.loss)
    assert torch.isfinite(out.logits).all()


def test_gemma4_vlm_shared_kv_states_forwarded():
    model = _model().eval().to(get_device_type())
    inputs = _on_device(_sample("text"))
    default = model(**inputs, use_cache=False)
    assert default.shared_kv_states is None

    out = model(**inputs, use_cache=False, return_shared_kv_states=True)
    assert set(out.shared_kv_states) == {"sliding_attention", "full_attention"}
    backbone = model.model(**inputs, use_cache=False, return_shared_kv_states=True)
    assert set(backbone.shared_kv_states) == set(out.shared_kv_states)


def test_gemma4_vlm_softcap_none_uses_fused_loss_path():
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4Config as VGemma4Config

    torch.manual_seed(76)
    payload = tiny_gemma4_config().to_dict()
    payload["text_config"] = {**payload["text_config"], "final_logit_softcapping": None}
    cfg = HFConfig.from_dict(payload)
    cfg._attn_implementation = "eager"
    hf = Reference(cfg).train()
    config = VGemma4Config.from_dict(payload)
    config._set_ops_implementation(make_eager_ops_config())
    ours = get_model_class(config)(config).train()
    ours.load_state_dict(hf.state_dict(), strict=True)
    hf.to(get_device_type())
    ours.to(get_device_type())
    inputs = _on_device(_sample("image"))
    labels = inputs["input_ids"].clone()
    labels[:, :-3] = -100
    ref = hf(**inputs, labels=labels, use_cache=False)
    out = ours(**inputs, labels=labels, use_cache=False)
    assert out.logits is None
    assert out.fused_linear_aux is None
    torch.testing.assert_close(out.loss, ref.loss, atol=EAGER_ATOL, rtol=EAGER_RTOL)


def test_gemma4_vlm_softcap_none_accepts_chunk_loss():
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4Config as VGemma4Config

    payload = tiny_gemma4_config().to_dict()
    payload["text_config"] = {**payload["text_config"], "final_logit_softcapping": None}
    config = VGemma4Config.from_dict(payload)
    ops = make_eager_ops_config()
    ops.cross_entropy_loss_implementation = "chunk_loss"
    config._set_ops_implementation(ops)
    model = get_model_class(config)(config).eval().to(get_device_type())
    assert model.veomni_ce.impl == "chunk_loss"
    inputs = _on_device(_sample("text"))
    labels = inputs["input_ids"].clone()
    labels[:, :-3] = -100
    out = model(**inputs, labels=labels, use_cache=False)
    assert out.logits is None
    assert torch.isfinite(out.loss)


@_CPU
def test_gemma4_multimodal_embedder_passes_config_to_rmsnorm(monkeypatch):
    import veomni.models.transformers.gemma4.modeling_gemma4 as m

    seen = {}
    real_rms_norm = m.Gemma4RMSNorm

    def capture(*args, **kwargs):
        seen["config"] = kwargs.get("config")
        return real_rms_norm(*args, **kwargs)

    monkeypatch.setattr(m, "Gemma4RMSNorm", capture)
    config = tiny_gemma4_config()
    config._set_ops_implementation(make_eager_ops_config())
    embedder = m.Gemma4MultimodalEmbedder(config.vision_config, config.text_config)
    assert seen["config"] is config.vision_config
    assert (
        embedder.embedding_pre_projection_norm.veomni_rms_norm.impl
        == config.vision_config.ops_config.rms_norm_implementation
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


@_CPU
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


@pytest.mark.parametrize("boundaries", [[0, 2, 4, 8], [0, 2, 4]])
def test_gemma4_visual_mask_accepts_cpu_packed_boundaries(boundaries):
    from veomni.models.transformers.gemma4.modeling_gemma4 import _vision_masks

    device = get_device_type()
    config = _model().config.text_config
    embeds = torch.zeros(2, 4, config.hidden_size, device=device)
    types = torch.ones(2, 4, dtype=torch.long, device=device)
    positions = torch.tensor([[0, 1, 0, 1], [0, 1, 2, 3] if boundaries[-1] == 8 else [0, 1, 0, 1]], device=device)
    masks = _vision_masks(config, embeds, None, None, positions, types, {"cu_seq_lens_q": torch.tensor(boundaries)})
    assert masks["full_attention"].shape == (2, 1, 4, 4)
    assert masks["sliding_attention"].shape == (2, 1, 4, 4)


@_CPU
def test_gemma4_long_visual_span_mask_matches_hf():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig as HFGemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import (
        create_masks_for_vision_model,
        get_block_sequence_ids_for_mask,
    )

    from veomni.models.transformers.gemma4.modeling_gemma4 import _vision_masks

    config = tiny_gemma4_text_config(layer_types=["sliding_attention", "full_attention"])
    config.sliding_window = 4
    config.use_bidirectional_attention = "vision"
    config._set_ops_implementation(make_eager_ops_config())
    length = 12
    embeds = torch.zeros(1, length, config.hidden_size)
    types = torch.ones(1, length, dtype=torch.long)
    mask = torch.ones(1, length, dtype=torch.long)
    positions = torch.arange(length)[None]
    ours = _vision_masks(config, embeds, mask, None, positions, types, {})
    hf_config = HFGemma4TextConfig.from_dict(config.to_dict())
    hf_config._attn_implementation = "eager"
    hf_config.sliding_window = config.sliding_window
    hf_config.use_bidirectional_attention = "vision"
    block_ids = get_block_sequence_ids_for_mask(types, device=embeds.device)
    reference = create_masks_for_vision_model(hf_config, embeds, mask, None, positions, block_ids)
    for key in ("full_attention", "sliding_attention"):
        torch.testing.assert_close(ours[key], reference[key], atol=0, rtol=0)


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


@pytest.mark.parametrize(
    ("kind", "fault", "match"),
    [
        ("image", "missing", "Missing image pixels"),
        ("video", "missing", "Missing video pixels"),
        ("image", "4d_attention_mask", "2D attention_mask"),
        ("image", "misaligned_spans", "per image or frame"),
        ("video", "misaligned_spans", "per image or frame"),
    ],
)
def test_gemma4_rejects_invalid_media_inputs(kind, fault, match):
    device = get_device_type()
    model = _model().eval().to(device)
    if fault == "misaligned_spans":
        token_id = getattr(model.config, kind + "_token_id")
        ids = torch.tensor([[2, token_id, token_id, 5, token_id, 6, 7, 8]], device=device)
        positions = torch.full((2, 8, 2), -1, device=device)
        positions[0, :4] = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=device)
        positions[1, :] = torch.tensor([[x, y] for y in range(2) for x in range(4)], device=device)
        pixels = torch.rand(2, 8, 12, device=device)
        if kind == "image":
            data = dict(input_ids=ids, pixel_values=pixels, image_position_ids=positions)
        else:
            data = dict(
                input_ids=ids,
                pixel_values_videos=pixels,
                video_position_ids=positions,
                num_frames_per_video=torch.tensor([2], device=device),
            )
    else:
        data = _on_device(_sample(kind))
        if fault == "missing":
            data.pop("pixel_values" if kind == "image" else "pixel_values_videos")
        else:
            length = data["input_ids"].shape[1]
            data["attention_mask"] = torch.ones(1, 1, length, length, device=device)
    with pytest.raises(ValueError, match=match):
        model(**data, use_cache=False)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("misaligned_image", "features and tokens"),
        ("video_frame_count", "Video frame counts"),
        ("video_negative", "positive"),
        ("video_zero", "positive"),
        ("video_trailing_zero", "positive"),
    ],
)
@_CPU
def test_gemma4_collator_rejects_invalid_media(case, match):
    model = _model()
    collate = MainCollator(
        data_collate_info=model.get_extra_collate_infos(), metadata_collate_func=model.get_metadata_collate_func()
    )
    if case == "misaligned_image":
        first, second = [_feature(_sample("image")) for _ in range(2)]
        # Four tokens in total, but the second sample would receive a patch from the first.
        first["image_mask"][4] = False
        second["image_mask"][5] = True
        features = [first, second]
    else:
        if case == "video_trailing_zero":
            feature = _feature(_sample("video"))
            counts = torch.tensor([2, 0])
        else:
            feature = _collated_video_feature()
            counts = {
                "video_frame_count": torch.tensor([1, 1]),
                "video_negative": torch.tensor([-1, 3]),
                "video_zero": torch.tensor([0, 1]),
            }[case]
        features = [{**feature, "num_frames_per_video": counts}]
    with pytest.raises(ValueError, match=match):
        collate(features)


@torch.no_grad()
def test_gemma4_static_visual_prefill():
    torch.manual_seed(82)
    model = _model().eval().to(get_device_type())
    data = _on_device(_sample("image"))
    args = dict(max_new_tokens=3, do_sample=False, eos_token_id=None, return_dict_in_generate=True, output_logits=True)
    dynamic = model.generate(**data, **args, cache_implementation="dynamic")
    static = model.generate(**data, **args, cache_implementation="static")
    torch.testing.assert_close(static.logits, dynamic.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)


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


@_CPU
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
    if softcap is None:
        assert plain.logits is None
    else:
        assert plain.logits is not None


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


@_CPU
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


@_CPU
def test_gemma4_e2b_audio_ple_matches_hf(tmp_path):
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4Config

    torch.manual_seed(224)
    payload = tiny_gemma4_config().to_dict()
    text = payload["text_config"]
    text.update(
        enable_moe_block=False,
        hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=text["vocab_size"],
        use_bidirectional_attention=None,
    )
    text.pop("is_causal", None)
    payload.update(
        audio_token_id=122,
        audio_config=dict(
            model_type="gemma4_audio",
            hidden_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            output_proj_dims=24,
            subsampling_conv_channels=[128, 4],
            attention_chunk_size=4,
            attention_context_left=5,
        ),
    )
    hf_config = HFConfig.from_dict(payload)
    hf_config._attn_implementation = "eager"
    ref = Reference(hf_config).train()
    cfg = Gemma4Config.from_dict(payload)
    cfg._set_ops_implementation(make_eager_ops_config())
    ours = get_model_class(cfg)(cfg).train()
    checkpoint = {
        name: param.detach().contiguous() for name, param in ref.state_dict().items() if name != "lm_head.weight"
    }
    save_file(checkpoint, tmp_path / "model.safetensors")
    load_model_weights(ours, str(tmp_path), init_device="cpu")
    ids = torch.tensor([[2, 122, 122, 5, 122, 8, 9]])
    features = torch.randn(2, 8, 128)
    mask = torch.arange(8)[None, :] < torch.tensor([8, 4])[:, None]
    kw = dict(
        input_ids=ids,
        input_features=features,
        input_features_mask=mask,
        labels=ids.masked_fill(ids == 122, -100),
        use_cache=False,
    )
    out = ours(**kw)
    expected = ref(**kw)
    torch.testing.assert_close(out.logits, expected.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    out.loss.backward()
    expected.loss.backward()
    torch.testing.assert_close(
        ours.model.embed_audio.embedding_projection.weight.grad,
        ref.model.embed_audio.embedding_projection.weight.grad,
        atol=EAGER_GRAD_ATOL,
        rtol=EAGER_GRAD_RTOL,
    )
    batch = dict(
        audio_features=[features[:1], features[1:, :4]],
        audio_feature_mask=[mask[:1], mask[1:, :4]],
        audio_mask=ids == 122,
    )
    ours.get_metadata_collate_func()(batch, None)
    packed = ours(**(kw | batch))
    torch.testing.assert_close(packed.logits, out.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    with pytest.raises(ValueError, match="per clip"):
        ours(**(kw | {"input_features": features.flip(0), "input_features_mask": mask.flip(0)}))

    with torch.no_grad():
        ours.eval()
        gen_inputs = {key: val for key, val in kw.items() if key not in ("labels", "use_cache")}
        greedy = ours.generate(**gen_inputs, max_new_tokens=2, do_sample=False)
        beams = ours.generate(**gen_inputs, max_new_tokens=2, do_sample=False, num_beams=2)
        assert greedy.shape[1] > ids.shape[1]
        assert beams.shape[1] > ids.shape[1]

        mixed_ids = torch.cat([ids, torch.full_like(ids, 7), torch.tensor([[2, 122, 5, 6, 7, 8, 9]])])
        mixed_features = torch.cat([features, features[1:2] + 1])
        mixed_mask = torch.cat([mask, mask[1:2]])
        _, expanded = ours._expand_inputs_for_generation(
            expand_size=2, input_ids=mixed_ids, input_features=mixed_features, input_features_mask=mixed_mask
        )
        expected_order = torch.tensor([0, 1, 0, 1, 2, 2])
        torch.testing.assert_close(expanded["input_features"], mixed_features[expected_order])
        torch.testing.assert_close(expanded["input_features_mask"], mixed_mask[expected_order])
        with pytest.raises(ValueError, match="Beam expansion requires unpacked"):
            ours._expand_inputs_for_generation(
                expand_size=2,
                input_ids=ids,
                **batch,
            )
