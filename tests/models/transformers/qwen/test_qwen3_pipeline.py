# Copyright 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Check pre-FSDP2 stage ownership against real Qwen3 parameter names."""

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config
from tests.models.tiny_configs import tiny_qwen3_omni_moe_config, tiny_qwen3_vl_config, tiny_qwen3_vl_moe_config
from veomni.models import get_model_class
from veomni.models.transformers.qwen3_pipeline import plan_qwen3_pipeline


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.mark.parametrize("make_config", [tiny_qwen3_vl_config, tiny_qwen3_vl_moe_config, tiny_qwen3_omni_moe_config])
def test_stage_modules_cover_each_checkpoint_parameter_once(make_config):
    config = make_config()
    config._set_ops_implementation(eager_ops_config())
    model = get_model_class(config)(config)
    first, last = plan_qwen3_pipeline(config, pp_size=2)
    prefix = "thinker." if hasattr(model, "thinker") else ""
    assert f"{prefix}model.visual" in first
    assert f"{prefix}model.language_model.embed_tokens" in first
    assert f"{prefix}lm_head" in last
    if prefix:
        assert "thinker.model.audio_tower" in first

    names = [f"{path}.{name}" for path in (*first, *last) for name, _ in model.get_submodule(path).named_parameters()]
    assert len(names) == len(set(names))
    assert set(names) == set(dict(model.named_parameters()))


def test_deepstack_prefix_and_custom_boundaries():
    config = tiny_qwen3_vl_config()
    config.text_config.num_hidden_layers = 8
    config.vision_config.depth = 8
    config.vision_config.deepstack_visual_indexes = [1, 4, 7]
    plan = plan_qwen3_pipeline(config, pp_size=4)
    assert plan == plan_qwen3_pipeline(config, pp_size=4, split_points=(3, 5, 7))
    custom = plan_qwen3_pipeline(config, pp_size=3, split_points=(3, 7))
    assert custom[1] == tuple(f"model.language_model.layers.{i}" for i in range(3, 7))
    with pytest.raises(ValueError, match="DeepStack"):
        plan_qwen3_pipeline(config, pp_size=2, split_points=(2,))
    with pytest.raises(ValueError, match="DeepStack"):
        plan_qwen3_pipeline(config, pp_size=7)
    with pytest.raises(ValueError, match="split points"):
        plan_qwen3_pipeline(config, pp_size=3, split_points=(4, 4))


@pytest.mark.parametrize("make_config", [tiny_qwen3_vl_config, tiny_qwen3_omni_moe_config])
def test_tied_embeddings_cannot_span_stages(make_config):
    config = make_config()
    head = getattr(config, "thinker_config", config)
    head.tie_word_embeddings = True
    head.text_config.tie_word_embeddings = False
    with pytest.raises(ValueError, match="tied"):
        plan_qwen3_pipeline(config, pp_size=2)


def test_backbone_without_output_head_is_rejected():
    # A backbone lacks the wrapper's output projection and module prefixes.
    config = tiny_qwen3_vl_config(architecture="Qwen3VLModel")
    with pytest.raises(ValueError, match="Qwen3VLForConditionalGeneration"):
        plan_qwen3_pipeline(config, pp_size=2)
