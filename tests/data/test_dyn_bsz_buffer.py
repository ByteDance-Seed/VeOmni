import pickle

import torch

from veomni.data.dynamic_batching import DynBszBuffer


def test_dyn_bsz_buffer_set_del_idxs_multi_get_flush_and_merge():
    buf = DynBszBuffer()
    for i in range(10):
        buf.append({"id": i, "attention_mask": torch.ones(4, dtype=torch.long)})

    # Two get_samples calls before flush must preserve exact order and skip already-selected indices.
    batch1 = buf.get_samples(n_token_per_iter=8)
    batch2 = buf.get_samples(n_token_per_iter=8)
    assert [s["id"] for s in batch1] == [0, 1]
    assert [s["id"] for s in batch2] == [2, 3]
    buf.flush()
    assert [s["id"] for s in buf._buffer] == list(range(4, 10))
    assert buf.all_token_cnt == 24
    assert isinstance(buf.del_idxs, set) and not buf.del_idxs

    other = DynBszBuffer()
    for i in range(10, 12):
        other.append({"id": i, "attention_mask": torch.ones(4, dtype=torch.long)})
    buf.merge(other)
    assert [s["id"] for s in buf._buffer] == list(range(4, 12))
    assert buf.all_token_cnt == 32


def test_dyn_bsz_buffer_unpickles_legacy_list_del_idxs():
    buf = DynBszBuffer()
    for i in range(4):
        buf.append({"id": i, "attention_mask": torch.ones(4, dtype=torch.long)})
    # Simulate a checkpoint saved before PR #1753 where del_idxs was a list.
    buf.del_idxs = []
    restored = pickle.loads(pickle.dumps(buf))
    assert isinstance(restored.del_idxs, set)
    selected = restored.get_samples(n_token_per_iter=8)
    assert [s["id"] for s in selected] == [0, 1]
    restored.flush()
    assert [s["id"] for s in restored._buffer] == [2, 3]
