# Gemma 4 Text Toy Config

Based on the text configuration of
[`google/gemma-4-26B-A4B`](https://huggingface.co/google/gemma-4-26B-A4B)
(`text_config` in the released `config.json`).

The fixture keeps the structure that Gemma 4 modeling switches on, and reduces
everything else:

- **Two layers, one `sliding_attention` and one `full_attention`.** Gemma 4
  resolves attention geometry per layer, so the two layer types carry different
  `head_dim` (16 vs 32) and different KV head counts (2 vs 1). A single-type
  fixture would silently drop the per-layer path.
- **`attention_k_eq_v: true`.** The full layer therefore has no `v_proj`; the
  value is the raw `k_proj` output after `v_norm`, with no `k_norm` or RoPE.
  This is the branch the 26B-A4B checkpoint actually uses.
- **Proportional RoPE on the full layer** (`partial_rotary_factor: 0.25`,
  `rope_theta: 1e6`) and default RoPE on the sliding layer. The proportional
  table returns `head_dim` values with the tail zero-filled, so it must keep
  `head_dim` at the shared width rather than a `head_dim * factor` width.
- **MoE on every layer** with four experts, `top_k_experts: 2` and a
  `moe_intermediate_size` (32) different from `hidden_size` (64), so expert
  weight layouts cannot be silently transposed.
- **`final_logit_softcapping: 30.0`** stays enabled: Gemma 4 applies it to the
  LM head output, and a disabled fixture would not exercise the softcap path
  before the loss.
- **`tie_word_embeddings: true`**, matching the released checkpoint.
- `hidden_size_per_layer_input: 0` (per-layer embeddings off) and
  `num_kv_shared_layers: 0` (no cross-layer KV sharing); the VeOmni port refuses
  the per-layer-embedding path explicitly instead of approximating it.

Vocabulary is 128, hidden size 64, four query heads, maximum sequence length
64. `sliding_window` is reduced to four tokens so short tests exercise both
mask types.
