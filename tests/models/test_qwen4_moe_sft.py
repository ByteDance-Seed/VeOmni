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

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.tiny_configs import tiny_qwen4_moe_config
from tests.tools.training_utils import make_eager_ops_config
from veomni.data import build_data_transform
from veomni.data.chat_template import build_chat_template
from veomni.data.data_collator import MainCollator
from veomni.models import build_foundation_model
from veomni.models.checkpoint import resolve_fqn_to_index_mapping_for_save
from veomni.models.checkpoint.weights import rename_checkpoint_keys
from veomni.trainer.vlm_trainer import VLMTrainer
from veomni.utils.constants import IGNORE_INDEX
from veomni.utils.save_safetensor_utils import get_model_save_state


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class TinyQwen4Tokenizer:
    """The tokenizer module exposes the checkpoint's Python chat encoder."""

    def convert_tokens_to_ids(self, token):
        assert token == "<|image_pad|>"
        return 120


class Qwen4ChatEncoder:
    def __init__(self, tokenizer):
        assert isinstance(tokenizer, TinyQwen4Tokenizer)

    def render_tokens_and_labels(self, messages, *, add_generation_prompt, **options):
        self.options = options
        assert [message["role"] for message in messages] == ["user", "assistant"]
        assert not add_generation_prompt
        if isinstance(messages[0]["content"], list):
            assert messages[0]["content"] == [
                {"type": "text", "text": "Before "},
                {"type": "image"},
                {"type": "text", "text": " after"},
            ]
            return [1, 7, 122, 120, 123, 8, 9, 2], [IGNORE_INDEX] * 6 + [9, 2]
        return [1, 7, 8, 9, 2], [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 9, 2]


def test_qwen4_moe_sft_keeps_qwen4_exp_packing_and_gradients(tmp_path):
    tiny_qwen4_moe_config().save_pretrained(tmp_path)
    options = {
        "torch_dtype": "float32",
        "init_device": "cpu",
        "ops_implementation": make_eager_ops_config(),
    }
    model = build_foundation_model(str(tmp_path), **options).eval()
    reference_path = Path(__file__).parents[1] / "toy_config/qwen4_exp_toy"
    reference = build_foundation_model(str(reference_path), **options).eval()
    reference.load_state_dict(model.state_dict(), strict=True)

    trainer = object.__new__(VLMTrainer)
    trainer.base = SimpleNamespace(
        args=SimpleNamespace(data=SimpleNamespace(max_seq_len=4, text_keys="dialog", mm_configs={})),
        model=SimpleNamespace(
            model_config=model.config,
            processor=None,
            chat_template=build_chat_template("qwen4", TinyQwen4Tokenizer()),
            unwrapped_module=model,
        ),
    )
    trainer._build_data_transform()
    messages = [
        {"role": "user", "content": "What is two plus two?"},
        {"role": "assistant", "content": ["Four."]},
    ]
    (example,) = trainer.base.data_transform({"dialog": messages})
    trainer.base.args.data.text_keys = "messages"
    trainer.base.args.data.mm_configs = {"template_kwargs": {"enable_thinking": False}}
    trainer._build_data_transform()
    (standard,) = trainer.base.data_transform({"messages": messages})
    assert trainer.base.model.chat_template.encoder.options["enable_thinking"] is False
    torch.testing.assert_close(example, standard)
    assert example["input_ids"].tolist() == [7, 8, 9, 2]
    assert example["labels"].tolist() == [IGNORE_INDEX, IGNORE_INDEX, 9, 2]
    assert example["position_ids"].shape == (3, 4)

    batch = {key: value.unsqueeze(1 if key == "position_ids" else 0) for key, value in example.items()}
    output = model(**batch, use_cache=False)
    expected = reference(**batch, use_cache=False)
    assert torch.isfinite(output.loss)
    torch.testing.assert_close(output.loss, expected.loss)
    torch.testing.assert_close(output.logits, expected.logits)
    output.loss.backward()
    expected.loss.backward()
    assert model.lm_head.weight.grad is not None
    torch.testing.assert_close(model.lm_head.weight.grad, reference.lm_head.weight.grad)

    ple_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    index = {ple_key: 0, "mtp.layers.0.weight": 1}
    assert model._convert_fqn_to_index_mapping(index) == {ple_key: 0}
    assert model._create_checkpoint_tensor_converter(model).should_skip_without_loading("mtp.layers.0.weight")


def test_qwen4_moe_fp32_head_matches_loss_and_log_probs_under_autocast(tmp_path):
    tiny_qwen4_moe_config().save_pretrained(tmp_path)
    model = build_foundation_model(
        str(tmp_path),
        torch_dtype="float32",
        init_device="cpu",
        ops_implementation=make_eager_ops_config(),
        config_kwargs={"head_dtype": "float32"},
    ).eval()
    model.config.text_config.use_cache = True
    ids = torch.tensor([[1, 7, 8, 9]])
    with pytest.raises(ValueError, match="use_cache=False"):
        model(input_ids=ids)

    head = model.lm_head.bfloat16()
    hidden = torch.randn(4, head.in_features, dtype=torch.bfloat16)
    inputs = dict(input_ids=ids, position_ids=torch.arange(4).unsqueeze(0), use_cache=False)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits = head(hidden)
        scores = model(**inputs).logits
        ce = model(**inputs, labels=ids).loss
        log_probs = model(**inputs, labels=ids, return_log_probs=True).fused_linear_aux.log_probs
        implicit = model(input_ids=ids, labels=ids, return_log_probs=True, use_cache=False)
    torch.testing.assert_close(logits, torch.nn.functional.linear(hidden.float(), head.weight.float()))
    torch.testing.assert_close(implicit.fused_linear_aux.log_probs, log_probs)
    expected = scores[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(ce, -expected.mean())
    torch.testing.assert_close(log_probs[:, :-1], expected)


def test_qwen4_template_masks_the_first_token_of_a_truncated_reply():
    template = build_chat_template("qwen4", TinyQwen4Tokenizer())
    messages = [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Reply"}]
    encoded = template.encode_messages(messages, max_seq_len=2)
    assert encoded["input_ids"] == [9, 2]
    assert encoded["labels"] == [IGNORE_INDEX, 2]


@pytest.mark.parametrize(
    "content", ["Before <image> after", ["<image>"], [{"type": "text", "text": "<image>"}], [{"type": "image"}]]
)
def test_qwen4_template_requires_an_image_for_each_marker(content):
    template = build_chat_template("qwen4", TinyQwen4Tokenizer())
    with pytest.raises(ValueError, match="matching images"):
        template.encode_messages([{"role": "user", "content": content}])


def test_qwen4_moe_accepts_a_consolidated_ple_checkpoint_key():
    config = tiny_qwen4_moe_config()
    config.text_config.split_ngram_parts = 1
    model = build_foundation_model(config, init_device="cpu", ops_implementation=make_eager_ops_config())
    prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
    source_key = f"{prefix}.weight"
    runtime_key = f"{prefix}.shard_0.weight"
    assert rename_checkpoint_keys({source_key: 0}, model) == {runtime_key: 0}
    assert runtime_key in dict(model.named_parameters())
    assert model._create_checkpoint_tensor_converter(model).is_dim0_zero_pad(runtime_key)

    # HF export filters the state dict against the prepared source index.
    index = resolve_fqn_to_index_mapping_for_save(model, {source_key: 3, "mtp.layers.0.weight": 4})
    assert index == {runtime_key: 3}
    assert resolve_fqn_to_index_mapping_for_save(model, index) == index
    saved = get_model_save_state(model, index)
    assert set(saved) == {runtime_key}
    torch.testing.assert_close(saved[runtime_key], model.get_parameter(runtime_key).to(torch.bfloat16))


class TinyImageProcessor:
    merge_size = 2

    def __call__(self, *, images, return_tensors):
        assert len(images) == 1
        assert return_tensors == "pt"
        return {"pixel_values": torch.randn(8, 3 * 2 * 4**2), "image_grid_thw": torch.tensor([[1, 4, 2]])}


def test_qwen4_moe_packs_coco_images_and_text_with_aligned_targets(tmp_path):
    tiny_qwen4_moe_config().save_pretrained(tmp_path)
    model = build_foundation_model(
        str(tmp_path), torch_dtype="float32", init_device="cpu", ops_implementation=make_eager_ops_config()
    )
    processor = SimpleNamespace(tokenizer=TinyQwen4Tokenizer(), image_processor=TinyImageProcessor())
    template = build_chat_template("qwen4", processor)
    transform = build_data_transform(
        "qwen4_moe",
        processor=processor,
        chat_template=template,
        position_id_func=model.get_position_id_func(),
        max_seq_len=32,
    )
    (text_example,) = transform(
        {"messages": [{"role": "user", "content": "Text"}, {"role": "assistant", "content": "Reply"}]}
    )
    messages = [{"role": "user", "content": ["Before <image> after"]}, {"role": "assistant", "content": "Reply"}]
    (image_example,) = transform({"images": [Image.new("RGB", (32, 16))], "messages": messages})
    assert image_example["input_ids"].tolist() == [1, 7, 122, 0, 0, 123, 8, 9, 2]
    assert image_example["image_mask"].nonzero().flatten().tolist() == [3, 4]
    assert image_example["labels"].tolist() == [IGNORE_INDEX] * 7 + [9, 2]
    with pytest.raises(ValueError, match="placeholders for 2 images"):
        template.encode_messages(messages, image_token_counts=[2, 4])
    with pytest.raises(ValueError, match="exceeding max_seq_len"):
        template.encode_messages(messages, max_seq_len=8, image_token_counts=[2])

    collator = MainCollator(metadata_collate_func=model.get_metadata_collate_func())
    batch = collator([text_example, image_example])
    assert batch["input_ids"].shape == batch["image_mask"].shape == batch["video_mask"].shape
    assert not batch["video_mask"].any()
    assert batch["image_mask"].nonzero()[:, -1].tolist() == [8, 9]
    assert batch["multimodal_metadata"]["image_grid_thw_list"] == [[1, 4, 2]]
    result = model(**batch, use_cache=False)
    assert torch.isfinite(result.loss)
    result.loss.backward()
    assert model.model.visual.patch_embed.proj.weight.grad is not None
