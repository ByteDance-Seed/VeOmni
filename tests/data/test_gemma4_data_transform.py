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

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.tiny_configs import tiny_gemma4_config
from tests.tools.training_utils import make_eager_ops_config
from veomni.data import build_data_transform, data_transform
from veomni.models import get_model_class


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _sample():
    ids = [2, 5, 123, 120, 120, 124, 9, 10, 11]
    pixel_values = torch.rand(1, 12, 12)
    grid = torch.tensor([[x, y] for y in range(2) for x in range(4)])
    image_position_ids = torch.cat([grid, torch.full((4, 2), -1)])[None]
    return {
        "input_ids": torch.tensor([ids]),
        "mm_token_type_ids": (torch.tensor([ids]) == 120).long(),
        "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
        "pixel_values": pixel_values,
        "image_position_ids": image_position_ids,
    }


def test_gemma4_transform(monkeypatch):
    class Tokenizer:
        bos_token_id, sot_token, eot_token = 2, "<turn>", "!"

        def encode(self, text, **kwargs):
            return [ord(c) for c in text]

    values = _sample()
    media = {k: values[k] for k in ("pixel_values", "image_position_ids")}
    monkeypatch.setattr(data_transform, "_prepare_vlm_media_inputs", lambda *a, **kw: (media, {}, None))
    processor = SimpleNamespace(
        tokenizer=Tokenizer(), image_token_id=120, video_token_id=121, replace_image_token=lambda inputs, i: "xx"
    )
    config = tiny_gemma4_config()
    config._set_ops_implementation(make_eager_ops_config())
    model = get_model_class(config)(config)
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


def test_gemma4_audio_transform_packs_variable_length_clips(monkeypatch):
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    from transformers.models.gemma4.processing_gemma4 import Gemma4Processor

    from veomni.data import MainCollator
    from veomni.data.multimodal import audio_utils

    class Tokenizer:
        bos_token_id, sot_token, eot_token = 2, "<turn>", "!"

        def encode(self, text, **kwargs):
            return [ord(c) for c in text]

    extractor = Gemma4AudioFeatureExtractor()
    processor = SimpleNamespace(
        tokenizer=Tokenizer(),
        image_token_id=1000,
        video_token_id=1001,
        audio_token_id=1002,
        audio_token=chr(1002),
        boa_token="{",
        eoa_token="}",
        feature_extractor=extractor,
    )
    processor.replace_audio_token = lambda audio, idx: Gemma4Processor.replace_audio_token(processor, audio, idx)
    monkeypatch.setattr(audio_utils, "fetch_audios", lambda audios, **kw: [torch.zeros(n).numpy() for n in audios])
    config = tiny_gemma4_config()
    config._set_ops_implementation(make_eager_ops_config())
    model = get_model_class(config)(config)
    transform = build_data_transform("gemma4", processor=processor, position_id_func=model.get_position_id_func())

    def sample(n):
        content = [{"type": "audio"}] if n else [{"type": "text", "text": "test"}]
        return transform(
            dict(
                messages=[dict(role="user", content=content), dict(role="assistant", content="yes")],
                audios=[n] if n else [],
            )
        )[0]

    features = [sample(1600), sample(0), sample(4800)]
    assert features[0]["audio_features"].shape[1] < features[2]["audio_features"].shape[1]
    assert features[1]["audio_mask"].sum() == 0
    collator = MainCollator(
        data_collate_info=model.get_extra_collate_infos(), metadata_collate_func=model.get_metadata_collate_func()
    )
    batch = collator(features)
    assert batch["audio_mask"].shape == batch["input_ids"].shape
    valid = batch["input_features_mask"][:, ::4]
    metadata = batch["multimodal_metadata"]["audio"]
    assert torch.equal(metadata["indices"], valid.flatten().nonzero().flatten())
    assert torch.equal(metadata["locations"], batch["audio_mask"].flatten().nonzero().flatten())
