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

from types import SimpleNamespace

import pytest
import torch
from transformers.models.gemma3.configuration_gemma3 import Gemma3Config, Gemma3TextConfig
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config
from tests.models.tiny_configs import tiny_gemma3_text_config
from veomni.models.configuration_base import as_veomni_config
from veomni.models.transformers.gemma3 import modeling_gemma3 as gemma3_modeling
from veomni.ops import VeomniOp
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type, get_torch_device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _build_tiny_gemma3_vlm(
    *, attn_implementation: str = "eager", sliding_window: int | None = None, mm_tokens_per_image: int = 4
):
    text_config = tiny_gemma3_text_config()
    if sliding_window is not None:
        text_config.sliding_window = sliding_window
    vision_config = SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=8,
        patch_size=4,
    )
    config = Gemma3Config(
        text_config=text_config,
        vision_config=vision_config,
        mm_tokens_per_image=mm_tokens_per_image,
        image_token_index=120,
        tie_word_embeddings=False,
    )
    ops = eager_ops_config()
    ops.attn_implementation = attn_implementation
    as_veomni_config(config, validate=False)._set_ops_implementation(ops)
    return gemma3_modeling.Gemma3ForConditionalGeneration(config)


def test_gemma3_vlm_registry_resolves_without_an_npu():
    from veomni.models.registry import MODELING_REGISTRY

    resolved = MODELING_REGISTRY["gemma3"]("Gemma3ForConditionalGeneration")
    assert resolved is gemma3_modeling.Gemma3ForConditionalGeneration


def test_gemma3_vlm_binds_instance_local_ops_and_runs_text_loss():
    model = _build_tiny_gemma3_vlm()

    assert isinstance(model.veomni_ce, VeomniOp)
    assert model.veomni_ce.impl == "eager"
    assert not model.model.vision_tower.use_head
    assert not hasattr(model.model.vision_tower, "head")
    assert model.model.language_model.layers[0].input_layernorm.veomni_rms_norm.variant == "offset"
    assert not hasattr(gemma3_modeling, "veomni_causal_lm_loss")

    input_ids = torch.tensor([[2, 5, 6, 7]])
    output = model(input_ids=input_ids, labels=input_ids, use_cache=False)
    assert torch.isfinite(output.loss)


def test_gemma3_vlm_text_only_distributed_batch_touches_visual_parameters(monkeypatch):
    model = _build_tiny_gemma3_vlm().eval()
    parallel_state = SimpleNamespace(fsdp_enabled=False)
    monkeypatch.setattr(gemma3_modeling, "get_parallel_state", lambda: parallel_state)
    input_ids = torch.tensor([[2, 5, 6, 7]])

    with torch.no_grad():
        baseline_logits = model(input_ids=input_ids, use_cache=False).logits
        parallel_state.fsdp_enabled = True
        distributed_logits = model(input_ids=input_ids, use_cache=False).logits
    torch.testing.assert_close(distributed_logits, baseline_logits)

    output = model(input_ids=input_ids, labels=input_ids, use_cache=False)
    output.loss.backward()
    visual_parameters = {
        **{f"vision_tower.{name}": parameter for name, parameter in model.model.vision_tower.named_parameters()},
        **{
            f"multi_modal_projector.{name}": parameter
            for name, parameter in model.model.multi_modal_projector.named_parameters()
        },
    }
    assert visual_parameters
    text_only_gradient_names = {name for name, parameter in visual_parameters.items() if parameter.grad is not None}
    assert text_only_gradient_names == visual_parameters.keys()
    assert all(torch.count_nonzero(parameter.grad) == 0 for parameter in visual_parameters.values())

    model.zero_grad(set_to_none=True)
    image_input_ids = torch.tensor([[2, 120, 120, 120, 120, 7]])
    image_output = model(
        input_ids=image_input_ids,
        pixel_values=torch.randn(1, 3, 8, 8),
        labels=image_input_ids,
        use_cache=False,
    )
    image_output.loss.backward()
    image_gradient_names = {name for name, parameter in visual_parameters.items() if parameter.grad is not None}
    assert image_gradient_names == text_only_gradient_names


def test_gemma3_vlm_sdpa_mask_preserves_packed_boundaries():
    config = Gemma3TextConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        sliding_window=3,
    )
    config._attn_implementation = "sdpa"

    masks = gemma3_modeling.create_gemma3_masks(
        config=config,
        inputs_embeds=torch.zeros(1, 5, 8),
        attention_mask=torch.ones(1, 5),
        past_key_values=None,
        position_ids=None,
        token_type_ids=torch.tensor([[0, 1, 1, 0, 0]]),
        cu_seq_lens_q=torch.tensor([0, 3, 5], dtype=torch.int32),
        attention_impl="sdpa",
    )

    for mask in masks.values():
        assert mask[0, 0, 2, 0]
        assert mask[0, 0, 1, 2]  # Image tokens remain bidirectional within their packed sample.
        assert not mask[0, 0, 3, 2]
        assert mask[0, 0, 4, 3]


@pytest.mark.parametrize("impl", ("eager", "sdpa", "veomni_sdpa"))
def test_gemma3_vlm_packed_sliding_window_matches_unpacked_for_wide_vision_block(impl):
    """Packed VLM sliding masks match unpacked AND(sliding_window, OR(causal, blockwise)) per document."""
    torch.manual_seed(0)
    model = _build_tiny_gemma3_vlm(attn_implementation=impl, sliding_window=3, mm_tokens_per_image=6).eval()
    text_config = model.config.get_text_config()

    # Sample 0 (len 7): text + 6-token image block (> sliding_window=3).
    # Sample 1 (len 5): adjacent 3-token image block + text across the packed boundary.
    tt_0 = torch.tensor([[0, 1, 1, 1, 1, 1, 1]])
    tt_1 = torch.tensor([[1, 1, 1, 0, 0]])
    tt_packed = torch.cat([tt_0, tt_1], dim=1)
    embeds_0 = torch.randn(1, 7, text_config.hidden_size)
    embeds_1 = torch.randn(1, 5, text_config.hidden_size)
    embeds_packed = torch.cat([embeds_0, embeds_1], dim=1)
    pos_0 = torch.arange(7).unsqueeze(0)
    pos_1 = torch.arange(5).unsqueeze(0)
    pos_packed = torch.cat([pos_0, pos_1], dim=1)
    cu_seqlens = torch.tensor([0, 7, 12], dtype=torch.int32)

    packed_masks = gemma3_modeling.create_gemma3_masks(
        config=text_config,
        inputs_embeds=embeds_packed,
        attention_mask=torch.ones(1, 12, dtype=torch.long),
        cache=None,
        position_ids=pos_packed,
        token_type_ids=tt_packed,
        cu_seq_lens_q=cu_seqlens,
        attention_impl=impl,
    )
    unpacked_0 = gemma3_modeling.create_gemma3_masks(
        config=text_config,
        inputs_embeds=embeds_0,
        attention_mask=torch.ones(1, 7, dtype=torch.long),
        cache=None,
        position_ids=pos_0,
        token_type_ids=tt_0,
        cu_seq_lens_q=None,
        attention_impl=impl,
    )
    unpacked_1 = gemma3_modeling.create_gemma3_masks(
        config=text_config,
        inputs_embeds=embeds_1,
        attention_mask=torch.ones(1, 5, dtype=torch.long),
        cache=None,
        position_ids=pos_1,
        token_type_ids=tt_1,
        cu_seq_lens_q=None,
        attention_impl=impl,
    )

    def _visible(mask: torch.Tensor) -> torch.Tensor:
        return mask[0, 0] if mask.dtype == torch.bool else mask[0, 0] == 0

    sliding_vis = _visible(packed_masks["sliding_attention"])
    assert not bool(sliding_vis[6, 1])  # distance 5 >= sliding_window=3 inside image block must be masked
    assert bool(sliding_vis[6, 4])  # distance 2 < sliding_window=3 stays visible
    assert bool(sliding_vis[1, 6])  # forward bidirectional attention within the image block stays visible
    assert not bool(sliding_vis[:7, 7:].any())
    assert not bool(sliding_vis[7:, :7].any())
    for key in ("full_attention", "sliding_attention"):
        packed_vis = _visible(packed_masks[key])
        torch.testing.assert_close(packed_vis[:7, :7], _visible(unpacked_0[key]))
        torch.testing.assert_close(packed_vis[7:, 7:], _visible(unpacked_1[key]))

    with torch.no_grad():
        packed_logits = model(
            inputs_embeds=embeds_packed,
            attention_mask=torch.ones(1, 12, dtype=torch.long),
            position_ids=pos_packed,
            token_type_ids=tt_packed,
            cu_seq_lens_q=cu_seqlens,
            use_cache=False,
        ).logits
        logits_0 = model(
            inputs_embeds=embeds_0,
            attention_mask=torch.ones(1, 7, dtype=torch.long),
            position_ids=pos_0,
            token_type_ids=tt_0,
            use_cache=False,
        ).logits
        logits_1 = model(
            inputs_embeds=embeds_1,
            attention_mask=torch.ones(1, 5, dtype=torch.long),
            position_ids=pos_1,
            token_type_ids=tt_1,
            use_cache=False,
        ).logits
    torch.testing.assert_close(packed_logits[:, :7], logits_0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(packed_logits[:, 7:], logits_1, atol=1e-5, rtol=1e-5)


def test_gemma3_vlm_attention_mask_is_all_ones_hint_skips_only_the_full_mask():
    config = Gemma3TextConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        sliding_window=3,
    )
    config._attn_implementation = "sdpa"
    cu_seq_lens_q = torch.tensor([0, 3, 5], dtype=torch.int32)

    # Without token_type_ids the packed SDPA fast path skips the full-attention
    # mask; the sliding mask is still materialized.
    masks = gemma3_modeling.create_gemma3_masks(
        config=config,
        inputs_embeds=torch.zeros(1, 5, 8),
        attention_mask=torch.ones(1, 5),
        past_key_values=None,
        position_ids=None,
        token_type_ids=None,
        cu_seq_lens_q=cu_seq_lens_q,
        attention_impl="sdpa",
        attention_mask_is_all_ones=True,
    )
    assert masks["full_attention"] is None
    assert masks["sliding_attention"] is not None

    # Image tokens stay bidirectional, so both masks are still materialized.
    masks = gemma3_modeling.create_gemma3_masks(
        config=config,
        inputs_embeds=torch.zeros(1, 5, 8),
        attention_mask=torch.ones(1, 5),
        past_key_values=None,
        position_ids=None,
        token_type_ids=torch.tensor([[0, 1, 1, 0, 0]]),
        cu_seq_lens_q=cu_seq_lens_q,
        attention_impl="sdpa",
        attention_mask_is_all_ones=True,
    )
    assert masks["full_attention"] is not None
    assert masks["sliding_attention"] is not None


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not ((IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) and get_torch_device().is_available()),
    reason="Gemma 3 mask hint on a device mask requires a visible CUDA or NPU device",
)
def test_gemma3_vlm_attention_mask_is_all_ones_hint_avoids_a_device_reduction():
    """A device padding mask is trusted through the collator hint, not reduced."""
    config = Gemma3TextConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        sliding_window=3,
    )
    config._attn_implementation = "sdpa"
    device = torch.device(get_device_type())

    masks = gemma3_modeling.create_gemma3_masks(
        config=config,
        inputs_embeds=torch.zeros(1, 5, 8, device=device),
        attention_mask=torch.ones(1, 5, device=device),
        past_key_values=None,
        position_ids=None,
        token_type_ids=None,
        cu_seq_lens_q=torch.tensor([0, 3, 5], dtype=torch.int32, device=device),
        attention_impl="sdpa",
        attention_mask_is_all_ones=True,
    )

    assert masks["full_attention"] is None
    assert masks["sliding_attention"] is not None


def test_gemma3_vlm_rejects_sequence_parallelism(monkeypatch):
    monkeypatch.setattr(
        gemma3_modeling,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=True),
    )

    with pytest.raises(ValueError, match="does not support sequence parallelism"):
        gemma3_modeling.Gemma3ForConditionalGeneration.get_extra_collate_infos(None)
