"""CPU equivalence tests for the generic token-prefix tree."""

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.prefix_tree import (
    PrefixTreeCollator,
    PrefixTreePlan,
    build_prefix_tree_plan,
    resolve_prefix_tree_plan,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
DT = torch.float64


def _cu(lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


def _pack(seqs):
    ids = torch.tensor([token for seq in seqs for token in seq], dtype=torch.long)[None]
    return ids, _cu([len(seq) for seq in seqs])


def _nested_sequences():
    # Two outer branches, with a third sequence that branches again inside the
    # first branch. The deepest common node is token 20.
    return [
        [10, 11, 12, 20, 21],
        [10, 11, 12, 30, 31],
        [10, 11, 12, 20, 40],
    ]


def test_nested_tree_compaction_and_expand():
    ids, cu = _pack(_nested_sequences())
    plan = build_prefix_tree_plan(ids, cu)

    assert plan is not None
    assert plan.node_count == 8
    assert plan.saved_tokens == 7
    assert torch.equal(plan.expand(plan.compact(ids, dim=1)), ids)
    assert plan.compact_ratio < 1.0


def test_no_sharing_returns_none():
    ids, cu = _pack([[1, 2, 3], [4, 5], [6, 7, 8, 9]])
    assert build_prefix_tree_plan(ids, cu) is None


def test_position_mismatch_is_not_merged():
    ids, cu = _pack([[1, 2, 3], [1, 2, 3]])
    positions = torch.stack([torch.arange(6), torch.arange(6)])
    positions[0, 3] = 1  # second sequence starts at token position 1
    assert build_prefix_tree_plan(ids, cu, position_ids=positions) is None


def test_multi_batch_position_ids_are_rejected():
    ids, cu = _pack([[1, 2], [1, 2]])
    positions = torch.zeros(2, 2, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="batch dimension"):
        build_prefix_tree_plan(ids, cu, position_ids=positions)


def test_leading_singleton_batch_position_ids_are_accepted():
    ids, cu = _pack([[1, 2, 3], [1, 2, 4]])
    per_sequence = torch.tensor([0, 1, 2, 0, 1, 2])
    positions = torch.stack([per_sequence, per_sequence, per_sequence]).unsqueeze(0)
    plan = build_prefix_tree_plan(ids, cu, position_ids=positions)
    assert plan is not None
    assert plan.position_ids.shape[0] == 3


def test_ancestor_mask_does_not_see_siblings():
    ids, cu = _pack(_nested_sequences())
    plan = build_prefix_tree_plan(ids, cu)
    assert plan is not None

    mask = plan.dense_attention_mask()[0, 0]
    nodes = plan.expand_index.tolist()
    branch_a = nodes[4]  # token 21
    branch_b = nodes[9]  # token 30
    deep_leaf = nodes[14]  # token 40
    deep_parent = nodes[13]  # token 20

    assert mask[deep_leaf, deep_parent]
    assert mask[deep_leaf, deep_leaf]
    assert not mask[deep_leaf, branch_a]
    assert not mask[deep_leaf, branch_b]


def test_lm_rows_match_expanded_logits():
    ids, cu = _pack(_nested_sequences())
    plan = build_prefix_tree_plan(ids, cu)
    assert plan is not None

    shift = torch.roll(ids, -1, 1)
    shift[0, cu[1:] - 1] = -100
    rows, labels, inverse = plan.lm_rows(shift)

    hidden = torch.randn(1, plan.node_count, 5, dtype=DT)
    head = torch.randn(50, 5, dtype=DT)
    compact_logits = hidden.index_select(1, rows) @ head.t()
    packed_logits = plan.expand(hidden) @ head.t()

    # All rows with the same node share the same hidden state; labels only
    # decide which rows survive deduplication.
    torch.testing.assert_close(compact_logits.index_select(1, inverse), packed_logits)
    assert labels.shape == (rows.numel(),)
    assert inverse.shape == (plan.total_length,)


def test_expand_gradient_sums_shared_nodes():
    ids, cu = _pack(_nested_sequences())
    plan = build_prefix_tree_plan(ids, cu)
    assert plan is not None

    hidden = torch.randn(1, plan.node_count, 4, dtype=DT, requires_grad=True)
    grad_out = torch.randn(1, plan.total_length, 4, dtype=DT)
    (plan.expand(hidden) * grad_out).sum().backward()

    expected = torch.zeros(plan.node_count, 4, dtype=DT)
    expected.index_add_(0, plan.expand_index, grad_out[0])
    torch.testing.assert_close(hidden.grad[0], expected)


def test_collator_payload_round_trip():
    ids, cu = _pack(_nested_sequences())
    batch = {"input_ids": ids, "cu_seq_lens_q": cu}
    collated = PrefixTreeCollator()(dict(batch))
    assert "prefix_tree" in collated

    plan = resolve_prefix_tree_plan(collated["prefix_tree"])
    assert isinstance(plan, PrefixTreePlan)
    assert plan.node_count == 8
    assert torch.equal(plan.expand(plan.compact(ids, dim=1)), ids)


def test_min_saved_tokens_can_disable_plan():
    ids, cu = _pack([[1, 2, 3], [1, 2, 4]])
    batch = {"input_ids": ids, "cu_seq_lens_q": cu}
    collated = PrefixTreeCollator(min_saved_tokens=10)(dict(batch))
    assert "prefix_tree" not in collated


def test_collator_excludes_tail_padding():
    ids = torch.tensor([[1, 2, 3, 4, 5, 1, 2, 3, 6, 7, 0, 0]], dtype=torch.long)
    # The last two entries are the padded tail; keep them in the batch but out
    # of the tree and out of the plan's total_length.
    cu = torch.tensor([0, 5, 10, 11, 12], dtype=torch.int32)
    collated = PrefixTreeCollator()(
        {
            "input_ids": ids,
            "cu_seq_lens_q": cu,
            "tail_padding_length": torch.tensor(2, dtype=torch.int32),
        }
    )
    plan = resolve_prefix_tree_plan(collated["prefix_tree"])
    assert plan is not None
    assert plan.total_length == 10
    assert plan.node_count == 7
