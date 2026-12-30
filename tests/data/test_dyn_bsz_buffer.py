from time import perf_counter

import torch

from veomni.data.dynamic_batching import DynBszBuffer


def test_dyn_bsz_buffer_set_del_idxs_preserves_order_and_scales_linearly():
    buf = DynBszBuffer()
    n = 4000
    for i in range(n):
        buf.append({"id": i, "attention_mask": torch.ones(4, dtype=torch.long)})

    t0 = perf_counter()
    # Select half of the buffer in one microbatch and flush.
    selected = buf.get_samples(n_token_per_iter=(n // 2) * 4)
    buf.flush()
    elapsed = perf_counter() - t0

    assert [s["id"] for s in selected] == list(range(n // 2))
    assert len(buf) == n // 2
    assert buf.all_token_cnt == (n // 2) * 4
    assert isinstance(buf.del_idxs, set) and not buf.del_idxs
    assert elapsed < 0.5, f"O(B) DynBszBuffer get_samples + flush took {elapsed:.3f}s"
