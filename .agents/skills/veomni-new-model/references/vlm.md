# VLM & Multimodal Wrapper Reference

Read `veomni/data/CONTRACT.md` for full collator and placeholder contracts.

## Registration & Architecture

- Register both the multimodal wrapper (`*ForConditionalGeneration`) and its text backbone `model_type` in `veomni/models/transformers/<m>/__init__.py`.
- Audit vision/audio towers, multimodal projectors, placeholder masks (`{modality}_mask`), and checkpoint namespaces independently from the text backbone (e.g., `language_model.model.*`, `vision_tower.*`).
- Set eager attention on the composite root config before constructing HF reference models in tests so vision/audio children inherit it.

## Sync-Free Metadata Precompute

Avoid per-step GPU->CPU `.tolist()` / `.item()` syncs inside ViT or Model forward:

1. Add a picklable module-level `collate_multimodal_metadata(batch, sp_pad)` helper in `modeling_<m>.py` that reads packed `image_grid_thw` / `video_grid_thw` CPU tensors once and writes `batch["multimodal_metadata"]` (appending SP-pad tail entries from `sp_pad`).
2. Expose `get_metadata_collate_func()` (returning the helper or a `functools.partial` over config constants — never an `nn.Module`) and, if audio/extra features exist, `get_extra_collate_infos()`.
3. In `Model.forward`, pop `multimodal_metadata` and pass per-modality `vit_metadata` to `get_image_features` / `get_video_features`.
4. Always preserve a runtime fallback when `multimodal_metadata` / `vit_metadata` is absent (for inference and third-party collators).
5. Add the model to `tests/models/transformers/test_model_forward_no_implicit_sync.py` to gate both sync freedom and fallback bitwise equivalence.

## Asymmetric Distributed Microbatches (`dummy_forward`)

When some ranks receive text-only microbatches while peer ranks receive images/videos:

- Run a minimal `dummy_forward` through every trainable modality tower (with host-side `vit_metadata`) and attach it to the text path with a `0.0 * ...` dependency so DDP/FSDP gradient reductions stay symmetric across ranks without changing loss or logits.
- Validate both `freeze_vit=true` and asymmetric `dummy_forward` paths in tests (`tests/models/transformers/` and `tests/e2e/test_e2e_parallel.py`).
