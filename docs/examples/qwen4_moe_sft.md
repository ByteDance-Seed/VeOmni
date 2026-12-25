# Qwen4 MoE supervised fine-tuning on Ascend

Use a `Qwen4MoeForConditionalGeneration` checkpoint and its official tokenizer
for both text and image conversations. The example configs use Transformers
5.27.0 and require `xgrammar==0.2.9` for the tokenizer. Set the world size
to a multiple of eight for the PLE and expert parallel groups of size eight
and four. Keep Ulysses and context parallel sizes at one with vision SDPA.
Qwen4 context parallelism is GPU-only. The loader skips the 31 `mtp.*`
tensors in the released Qwen4-35B-A3B checkpoint. They are not trained.

Put one conversation in each JSONL record under `messages`, or set
`data.text_keys` to the conversation field in your dataset. Each message
has a role and content. Text-only examples are truncated from the left.
The first retained token is excluded from the loss because its preceding
context was removed. For images, include an `images` list in the
same order as the user message's `<image>` markers, including markers
in list text parts. The transform masks image
tokens from the loss and rejects a mismatch in counts. Shorten an image
conversation or reduce image resolution if it exceeds the token budget
after expansion. The examples do not load video or audio.

Both presets, including COCO, retain the official encoder defaults to match
the checkpoint's chat template. The encoder uses high reasoning effort,
preserves prior reasoning, adds a system instruction and supervises the closing
`</think>` token even on plain replies. Left truncation can remove the instruction.
For non-reasoning SFT, add the following under `data.mm_configs` before running
the example, keeping any existing image settings:

```yaml
template_kwargs:
  enable_thinking: false
```

The same mapping accepts the encoder's `reasoning_effort` and
`preserve_thinking` options. The encoder validates their combination.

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
router replay hook in `veomni.utils.moe_router_replay` during actor
recomputation. Without an active replay hook the router selects its own experts.

For a single unpadded text sequence without sequence parallelism, set
`use_cache=False` and omit `position_ids` and `attention_mask` to use sequential positions.
Pack multiple sequences into a single row and pass explicit `position_ids`.
The model requires a packed batch size of one. With Ulysses or context
parallelism, the collator must also supply `cu_seq_lens_q`, the cumulative
sequence lengths before splitting the batch across ranks. For two packed
sequences of lengths 3 and 5, each rank receives `[0, 3, 8]`.

When `build_foundation_model` loads a config from a path, pass
`config_kwargs={"head_dtype": "float32"}` to compute the output projection
in FP32 for logits, cross-entropy and token log probabilities. If you pass
a `PretrainedConfig` object instead, set `config.head_dtype = "float32"`
before calling the builder. The builder only applies `config_kwargs` when
loading from a path. This option leaves parameter storage unchanged. With
the default `head_dtype=None`, the projection follows the model's usual
precision and autocast settings. For frozen n-gram tables, see
[frozen PLE](qwen4_exp_frozen_ple.md). If the rollout backend does not restore
frozen tables automatically, load the original checkpoint on the rollout
workers and preserve the tables across sleep and wake cycles. With a vLLM
build that supports `sleep_preserve_parameter_names`, the corresponding
verl overrides are

```shell
actor_rollout_ref.rollout.load_format=safetensors \
'+actor_rollout_ref.rollout.engine_kwargs.vllm.sleep_preserve_parameter_names=["*.ple.ple_embedding.ngram_embedding.*"]'
```
