# Gemma 4 E2B

Gemma 4 E2B uses the same VeOmni Gemma 4 registry and checkpoint layout as
26B-A4B. On Transformers 5.24.1 the dense E2B path uses per-layer token
embeddings and a context projection. Shared-KV layers require non-reentrant
activation checkpointing.

Use the [Gemma 4 multimodal recipe](../../configs/multimodal/gemma4.yaml) with
a local E2B checkpoint and its processor. For audio SFT, each typed
`{"type": "audio"}` user turn consumes the next item in the sample's
`audios` list. Audio clips are padded within the packed batch; only the
valid subsampled frames are inserted. Use `ulysses_size: 1`.
The audio encoder uses eager attention. The existing composite model
accepts eager or SDPA for the language and vision towers, and checkpoints
with logit softcapping require eager cross entropy.

When passing `inputs_embeds` directly with PLE enabled, also pass
`per_layer_inputs`, computed from the original token IDs (use the pad ID
at image, video, and audio placeholders). Ordinary calls with
`input_ids` compute these embeddings internally. The
[text recipe](../../configs/text/gemma4.yaml) can load an E2B composite
checkpoint as text-only without reading its vision and audio weights.
