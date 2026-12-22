# Qwen4 MoE supervised fine-tuning on Ascend

Use a `Qwen4MoeForConditionalGeneration` checkpoint and its official tokenizer
for both text and image conversations. The example configs use Transformers
5.24.1 and require `xgrammar==0.2.9` for the tokenizer. Set the world size
to a multiple of eight for the PLE and expert parallel groups of size eight
and four. Keep Ulysses and context parallel sizes at one with vision SDPA.

For text, put one conversation in each JSONL record under `messages`. Each
message has a role and content. For images, include an `images` list in the
same order as the user message's `<image>` markers. The transform masks image
tokens from the loss and rejects a mismatch in counts. Shorten an image
conversation or reduce image resolution if it exceeds the token budget
after expansion. The examples do not load video or audio.

```shell
bash train.sh tasks/train_vlm.py configs/text/qwen4_moe_sft.yaml \
    --model.model_path ./Qwen4-35B-A3B --data.train_path ./text.jsonl

bash train.sh tasks/train_vlm.py configs/multimodal/qwen4_moe/qwen4_moe_coco_sft.yaml \
    --model.model_path ./Qwen4-35B-A3B --data.train_path ./coco.jsonl
```

## Reusing the checkpoint for an RL actor

Router replay and PLE freezing are independent. For rollout routing replay
(R3), the rollout engine must return the selected expert IDs for each token
and MoE layer. The trainer supplies those IDs through the
[router replay hook](../../veomni/utils/moe_router_replay.py) during actor
recomputation. Without an active replay hook the router selects its own experts.

When `build_foundation_model` loads a config from a path, pass
`config_kwargs={"head_dtype": "float32"}` to compute the output projection
in FP32 for logits, cross-entropy and token log probabilities. If you pass
a `PretrainedConfig` object instead, set `config.head_dtype = "float32"`
before calling the builder. The builder only applies `config_kwargs` when
loading from a path. This option leaves parameter storage unchanged. With
the default `head_dtype=None`, the projection follows the model's usual
precision and autocast settings. For frozen n-gram tables, see
[frozen PLE](qwen4_exp_frozen_ple.md).
