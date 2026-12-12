# Data Pipeline Contract (`veomni/data/`)

Hard invariants for collation, packing, dynamic batching, sequence-parallel slicing, multimodal metadata precompute, and resume cursors.

## `MainCollator` 3-Stage Pipeline (`veomni/data/data_collator.py`)

1. `PrecomputePositionIDsCollator` — fills `position_ids = torch.arange(seq_len)` if absent.
2. `PackingCollator` — concatenates micro-batch samples along sequence dim using `DataCollateInfo` (`DEFAULT_DATA_COLLATE_INFO`), setting `labels[0] = IGNORE_INDEX` (-100) on each non-first sample to prevent cross-sample supervision.
3. `SequenceParallelCollator` (SP enabled only) — executes in **strict load-bearing order**:
   1. Label shift + SP padding (`attention_mask` must use `sp_pad_value=1`, asserted in `MainCollator.__post_init__`)
   2. Slice across SP ranks only batch fields with `DataCollateInfo.sp_slice=True` (except `position_ids`; fields with `sp_slice=False`, including default `attention_mask`, remain full-length)
   3. Compute FlashAttention kwargs on **full** `position_ids` (`add_flash_attention_kwargs_from_position_ids`)
   4. Slice `position_ids` across SP ranks
   5. Invoke `metadata_collate_func(batch, vit_sp_pad)` last (receives SP-sliced `position_ids`)

Reordering stages 3–5 corrupts `cu_seq_lens`, misaligns positions/labels, or hands the wrong `position_ids` shape to `metadata_collate_func`.

## Packing, Segment Boundaries & Dynamic Batching

- `position_ids == 0` marks packed segment boundaries for FlashAttention varlen (`cu_seq_lens_q/k` computed in CPU workers before model forward — never recomputed per-layer on GPU). For 3D multimodal `position_ids` `(B, dim, L)`, FA uses row 0 `[:, 0, :]`.
- `IGNORE_INDEX` (`-100`) masks loss on non-target turns and pack boundaries; all custom transforms must preserve it.
- `train.dyn_bsz_count_mode` (`veomni/data/dynamic_batching.py`, `veomni/data/data_loader.py`, `veomni/data/dataset.py`):
  - `"total"` (default): counts `attention_mask.sum()` (`input_ids` fallback).
  - `"effective"`: `get_length_by_labels_fn` counts supervised tokens (`!= IGNORE_INDEX`) before packing and SP label shifts, checking `labels`, then `packed_labels`, then `conversation_list` metadata, and falling back to total length (`get_length_fn`) when absent. Enforces a physical-token cap of `ceil(micro_batch_size * max_seq_len * dyn_bsz_physical_overflow_ratio)` (`dyn_bsz_physical_overflow_ratio` defaults to `1.5`; `DynBszBuffer.get_samples()` still admits a single first sample if it alone exceeds the cap).
- With FA varlen, `attention_mask` remains all-ones over packed length; sample visibility comes from `position_ids` / `cu_seq_lens`.

## Multimodal Preprocessing & CPU Metadata Precompute

- Negative placeholder IDs in `veomni/utils/constants.py`: `IMAGE_INPUT_INDEX = -200`, `VIDEO_INPUT_INDEX = -300`, `AUDIO_INPUT_INDEX = -400`. Mask keys follow `{modality}_mask` (`image_mask`, `video_mask`, `audio_mask`).
- Transform orchestrators differ in tokenization/masking ownership (`process_sample_qwen_vl`, `process_sample_minimax_m3_vl`, `process_sample_qwen_omni` in `veomni/data/data_transform.py`) — inspect the target transform rather than assuming a single shared order.
- **Model-owned metadata precompute** (avoids per-step GPU->CPU syncs in ViT/Model forward):
  - `get_metadata_collate_func() -> Callable | None`: returns a **picklable** module-level helper (or `functools.partial` over config constants, never an `nn.Module`) with signature `(batch: dict, sp_pad: dict[str, int]) -> None`. Reads packed `image_grid_thw` / `video_grid_thw` CPU tensors once via `.tolist()` and writes `batch["multimodal_metadata"]` (including `vit_*_cu_seqlens`, `vit_*_max_seqlen`, and SP-pad tail entries).
  - `get_extra_collate_infos() -> dict`: optional extra `DataCollateInfo` tuples (e.g. audio features for Omni models).
  - `Model.forward` pops `multimodal_metadata` and passes per-modality `vit_metadata` to `get_image_features` / `get_video_features`; `dummy_forward` builds `vit_metadata` host-side.
  - Every consumer **must** retain a runtime fallback when `multimodal_metadata` or `vit_metadata` is absent (for third-party collators and inference scripts).
  - Regression gates: `tests/data/test_mm_metadata.py` and `tests/models/transformers/test_model_forward_no_implicit_sync.py`.
  - Wired consumers include qwen2/2.5/3 VL(+MoE), qwen2.5/3 omni, minimax_m3_vl, and `glm5_next` (same temporal-unroll cu_seqlens formula as qwen3_vl; no M-RoPE — `get_position_id_func` returns 1D arange).

## DiT Fixed Microbatches & Resume Cursors

- `DiTTrainer` honors `train.micro_batch_size` with `dyn_bsz=false`; `DiTDataCollator` produces dict-of-lists microbatches, models return `outputs.loss` as a `dict[str, Tensor]` of sample-mean scalar losses, and packing/SP remain model-owned (e.g. MiniMax H3 and H3-Image pack independent segments, offset timestep indices, and average weighted target-only sample losses while excluding reference conditioning rows).
- Iterable datasets shard by `dp_rank` (`veomni/data/dataset.py`); `GlobalStateCallback` persists dataloader cursors **per rank** (`loader/rank_{N}.pt`) so resume restores each rank's own shard rather than replaying rank 0.
