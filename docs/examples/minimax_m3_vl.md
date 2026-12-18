# MiniMax M3 VL

MiniMax M3 VL is registered as `minimax_m3_vl` under VeOmni's transformers backend. The standalone modeling module is based on the pinned `transformers==5.24.1`: `transformers.models.minimax_m3_vl` first shipped in 5.12, and 5.16 changed the indexer to select key blocks per KV group and renamed the vision tower argument to `grid_thw`. The VeOmni patches target the 5.24.1 API (5.23.0 split the vision rotary embedding into a separate class).

GPU:

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/minimax_m3_vl/minimax_m3_vl.yaml
```

NPU:

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/minimax_m3_vl/minimax_m3_vl_npu.yaml
```

The public checkpoint can be referenced through either Hugging Face or ModelScope:

- Hugging Face: `MiniMaxAI/MiniMax-M3`
- ModelScope: `MiniMax/MiniMax-M3`

## Files

- `configs/multimodal/minimax_m3_vl/minimax_m3_vl.yaml` (GPU)
- `configs/multimodal/minimax_m3_vl/minimax_m3_vl_npu.yaml` (NPU)
- `veomni/models/transformers/minimax_m3_vl/modeling_minimax_m3_vl.py`
- `veomni/models/transformers/minimax_m3_vl/processing_minimax_m3_vl.py`
- `veomni/models/transformers/minimax_m3_vl/parallel_plan.py`
- `veomni/models/transformers/minimax_m3_vl/checkpoint_tensor_converter.py`

## Public weight export

The model registers `MiniMaxM3VLCheckpointTensorConverter` for public-checkpoint
loading and explicit public-layout export. Consumers such as verl call
`get_checkpoint_tensor_converter(model).export_weights(model)`, using the same
dispatch as DeepSeek V4. No M3 conversion is needed in the consumer.

The hook delegates FSDP gathering, EP reconstruction, and per-expert splitting
to `veomni.models.checkpoint.convert.export_weights`. Its optional
`num_experts` argument supplies the global count, validates EP-local stacks,
and avoids broadcasting stacks already reconstructed across EP. Existing
callers without that argument retain the EP-local-stack convention.

M3 then reverses the public checkpoint mapping: expert `gate/up/down` become
`w1/w3/w2`, dense and shared `gate_up` are split, and language, indexer, vision,
and projector names are restored. Unsupported names and shapes raise errors.
Tensors retain their dtypes and the model state dict is not mutated. All ranks
must consume the generator in the same order. Consume or copy each yielded
tensor before advancing, because EP broadcasts reuse temporary buffers.

For delta synchronization, call `converter.export_shard_layout(name, shape, config)`
with the global shape of the fused parameter, including all experts. The returned
public names and shapes follow flattened source storage order. Use this order
to map local shard offsets, even when the full export iterator emits keys in a
different order. This metadata lookup does not gather weights.

This hook does not replace VeOmni's native DCP or HF writers. Training saves
still use internal names and fused tensors; their existing dtype policy and
resume behavior are unchanged. Public checkpoints load through `convert()`;
native fused checkpoints still pass through the loader unchanged.

`tests/models/base/test_checkpoint_tensor_converter.py` covers the complete public
key layout, export/load round trips, dtype preservation, mocked EP reconstruction,
DTensor staging, and invalid shapes. Real accelerator collectives require the
corresponding distributed environment.

## Data Path

The `minimax_m3_vl` data transform reuses VeOmni's multimodal fetch and collate pipeline, then delegates image/video tensorization and conversation rendering to the MiniMax Hugging Face processor:

- `processor.image_processor(..., return_tensors="pt")` emits `pixel_values` and `image_grid_thw`.
- `processor.video_processor(..., return_metadata=True)` emits `pixel_values_videos`, `video_grid_thw`, and metadata used to expand MiniMax video timestamp tokens.
- `processor.apply_chat_template(..., tokenize=False)` applies the checkpoint's native MiniMax conversation protocol; VeOmni tokenizes the rendered string and masks the generation header, non-assistant turns, and visual placeholders in the labels.
- `MODEL_PROCESSOR_REGISTRY` maps both `MiniMaxM3VLProcessor` (upstream) and `MiniMaxVLProcessor` (the class in the checkpoint's bundled `processing_minimax.py`) to `veomni/models/transformers/minimax_m3_vl/processing_minimax_m3_vl.py`, so training always runs the transformers>=5.16 implementation the standalone modeling is written against, whatever the checkpoint's `auto_map` resolves to. Training never uses the checkpoint's bundled processor: the loader's initial `AutoProcessor` call (with `trust_remote_code=True`) still imports it once to read its class name, then VeOmni's processor replaces it, and that processor does not go through `AutoProcessor` / `ProcessorMixin.from_pretrained` at all. Instead it builds the tokenizer and the transformers-native `MiniMaxM3VLImageProcessor` / `MiniMaxM3VLVideoProcessor` by concrete class (each reads all its parameters from the checkpoint's own config files) and wires the chat template in explicitly. This sidesteps two ways the public `MiniMaxAI/MiniMax-M3` layout is unusable:
  - Its `preprocessor_config.json` declares the image/video processors *only* through a `trust_remote_code` `auto_map` (no `image_processor_type` / `video_processor_type`). Going through `AutoProcessor` would demand remote code — and once `get_model_processor` strips `trust_remote_code`, the loader's fallback masks the failure as a misleading *"does not appear to have a file named processor_config.json"*. Building the native classes by name needs no remote code.
  - The bundled `MiniMaxVLProcessor.__init__` drops `**kwargs` and so loses the `chat_template.jinja` that `from_pretrained` passes through it (checkpoints that keep the template in `tokenizer_config.json` land in the same state). VeOmni takes the template straight from the tokenizer, which parses whichever file carries it, so the template is never lost — which otherwise surfaces as *"this processor does not have a chat template"* on the first sample.
- `MainCollator` packs `pixel_values`, `pixel_values_videos`, `image_grid_thw`, and `video_grid_thw` through the existing VLM-collate rules.
- The MiniMax model exposes `get_metadata_collate_func()`, which converts packed `image_grid_thw` / `video_grid_thw` into `multimodal_metadata` grid lists on CPU. The vision tower consumes those lists to avoid calling `grid_thw.tolist()` inside the CUDA/NPU forward path.

MiniMax placeholder ids are preserved in `input_ids`, and the data transform precomputes `image_mask` / `video_mask` from them; the patched forward scatters vision features with those masks and only falls back to `config.image_token_id` / `config.video_token_id` lookups when a caller passes no masks (under sequence parallelism it first gathers the sharded `input_ids`, as the Qwen-VL models do). Under sequence parallelism the gathered vision features are trimmed to the real `sum(t * h * w) // spatial_merge_size**2` tokens, dropping the features of the vision tower's SP-padding tail, so both paths see one feature per placeholder. Labels for placeholder tokens are masked with `IGNORE_INDEX`.

Conversations may contain `system`, `user`, and `assistant` turns; assistant reasoning written as `<mm:think>…</mm:think>` before the answer is kept in every turn, as the checkpoint template renders it. Assistant-only labels come from rendering the conversation turn by turn, and a sample whose rendering rewrites an earlier turn is rejected. Tool-call conversations are not supported: the checkpoint template requires `tool_calls` to be structured on the preceding assistant turn, which VeOmni's conversation format does not carry.

## Router replay

MiniMax M3 calls the router replay hook once per sparse layer. Dense layers do not call it.
For rollout traces indexed by absolute decoder layer, map each router to its decoder layer
or skip dense slots before consuming targets in call order. The router uses the replayed
indices to gather and normalize the original sigmoid scores without the selection bias.

## Current Scope

This recipe covers config loading, standalone modeling import, MiniMax processor-shaped VLM samples, FSDP2 training, checkpoint conversion, multimodal metadata wiring, expert parallelism, and packed Ulysses sequence parallelism. Only the multimodal `MiniMaxM3SparseForConditionalGeneration` is supported; the text-only `MiniMaxM3VLForCausalLM` is not registered. Context parallelism is not supported, so keep `cp_size: 1`.

`train.freeze_vit` and `train.vit_lr` apply to `model.vision_tower`; the `multi_modal_projector` stays trainable with the language model's learning rate.

The sparse-attention indexer (`self_attn.indexer.*`) is frozen and keeps its checkpoint values: its top-k block selection is not differentiable and no indexer loss is computed, so it would receive no gradient anyway. The sparse layers rely on this under Ulysses: the index K is gathered with a fixed-size all-gather that is not differentiable, so training the indexer (for example with an indexer loss) would first need an autograd-aware gather there. MiniMax has not published how the indexer is handled in post-training. LoRA has not been validated for this model; because LoRA matches `target_modules` by name suffix, targets such as `q_proj` / `k_proj` would also wrap the frozen indexer projections, so exclude them with a regex (string) `exclude_modules`, e.g. `exclude_modules: '.*\.indexer\..*'`; the list form matches name suffixes only.

`model.ops_implementation.attn_implementation` selects the backend of the vision tower and of the dense (`full_attention`) language layers. Keep it on a FlashAttention variant: neither passes an attention mask, so both rely on the varlen metadata to isolate multiple images/videos and packed samples, and VeOmni's `veomni_*` attention adapter (what `flash_attention_2/3/4` resolve to) performs the Ulysses all-to-all when `ulysses_size > 1`; other backends are rejected for multiple media inputs, and under Ulysses. The dense language layers reject them for any input, even a single sequence: the patched language model builds no causal mask, and eager attention, for one, would then let every token attend to future tokens. Each decoder layer keeps its input and output in local packed `[1, T_local, D]` form and applies RoPE to local Q/K before communication. Sparse (`minimax_m3_sparse`) layers do their own Ulysses exchange: the main Q/K/V use the sequence/head all-to-all, the per-KV-group index Q is split across ranks exactly like K, and the single-head index K is all-gathered with a fixed-size gather. Their block selection and attention then run through the packed TND operators in `veomni/ops/kernels/minimax_sparse_attention/`, which take the standard `cu_seq_lens_q` / `max_length_q` varlen metadata.

Set `model.ops_implementation.minimax_sparse_attention_implementation` to `eager` for the PyTorch reference on any device or `torch_npu` for Ascend fused attention with FP16 or BF16 inputs. By default, Ascend uses `torch_npu.npu_fusion_attention` and other devices use PyTorch. Both implementations right-pad internally. Eager attention broadcasts one mask per KV group across its query heads. Its per-head scores still grow quadratically with the longest sequence in the pack. The NPU backend expands a multi-group mask only when the fused operator requires one mask per query head.

The table shows peak allocated GPU memory for one eager sparse attention layer on a single NVIDIA H100 80 GB HBM3 with PyTorch `2.11.0+cu130`. Both runs used BF16, one 4096-token sequence, 64 query heads, 4 KV groups, head dimension 128, and 16 selected blocks of 128 tokens each. Block indices were precomputed. The peaks were measured with `torch.cuda.max_memory_allocated()` after warm-up, with gradients enabled for Q, K, and V.

| Mask layout | Forward peak (GiB) | Forward + backward peak (GiB) |
| --- | ---: | ---: |
| Per query head (`f63e2909`) | 13.393 | 16.446 |
| Per KV group | 10.580 | 16.446 |

Broadcasting the mask across query heads saved 2.813 GiB (21.0%) at the forward peak. Both runs peaked at 16.446 GiB over the full forward and backward pass.

The language model accepts only packed input: VeOmni's collator (or verl's remove-padding path) supplies the varlen kwargs, and a caller without them may pass one sequence with batch size 1 and no padding, which is run as a single-segment pack (an `attention_mask`, if given, must be all ones; a padded mask is rejected). Padded `[B, S]` batches (e.g. verl `use_remove_padding=False`), KV cache / `generate`, and context parallelism are rejected with an explicit error.

MiniMax's Gemma-style RMSNorm uses the `rms_norm/offset` op, selecting `liger_kernel` on GPU and `torch_npu` on NPU by default according to `model.ops_implementation.rms_norm_implementation`.

MiniMax routed experts use the `moe_experts/swiglu_oai` op variant (`eager`, `fused_triton`, `fused_npu`). It preserves the model's clamped `(up + 1) * gate * sigmoid(alpha * gate)` activation while reusing VeOmni's standard fused paths and EP token dispatch; other implementations such as `fused_quack` are rejected at model build, and Cambricon MLU is not supported. The eager expert loop requires all experts on each rank. Enable EP with `fused_triton` on GPU or `fused_npu` on NPU:

```yaml
model:
  ops_implementation:
    moe_implementation: fused_triton  # use fused_npu on NPU
  accelerator:
    ep_size: 8
```

Router auxiliary load balancing is intentionally disabled for MiniMax M3. The upstream Switch-style loss recomputes routing with `softmax(router_logits)`, while MiniMax selects experts with `sigmoid(router_logits) + e_score_correction_bias`; these can select different experts. Keep `output_router_logits=false`. VeOmni raises an error if router-logit capture is requested until a MiniMax-specific balancing recipe is available.

The public MiniMax checkpoint stores separate per-expert `w1`/`w2`/`w3` tensors. Its runtime converter must first assemble the complete fused expert tensor, so keep `model.extra_parallel_stream_load=false` (the default) when loading this checkpoint. Only enable streaming after exporting the checkpoint in the fused VeOmni/Hugging Face v5 layout.

Exported Hugging Face weights (`save_hf_weights`) use the transformers-native layout: `model.language_model.*`, fused `mlp.experts.gate_up_proj` / `down_proj`, `self_attn.indexer.*`, and a `config.json` with `layer_types` / `index_*` fields. Transformers loads them directly. For online actor weight sync to a vLLM or SGLang rollout initialized with the original MiniMax config, use the [public weight export hook](#public-weight-export).
