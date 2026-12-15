import types
from contextlib import nullcontext

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.data_transform import process_dpo_example
from veomni.utils.constants import IGNORE_INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _fake_ps(sp_enabled: bool, sp_size: int = 1, sp_rank: int = 0):
    return types.SimpleNamespace(sp_enabled=sp_enabled, sp_size=sp_size, sp_rank=sp_rank, dp_size=1, dp_group=None)


class _FakeChatTemplate:
    """Returns messages directly as tokenized output, enabling deterministic tests."""

    def encode_messages(self, messages, max_seq_len=None):
        return {"input_ids": messages, "attention_mask": [1] * len(messages), "labels": [IGNORE_INDEX] + messages[1:]}


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return list(range(len(text)))


# ---- process_dpo_example tests ----


def test_dpo_conversation_format():
    """Conversation-format DPO: flat 1-D concat with position_ids reset and correct keys."""
    sample = process_dpo_example({"chosen": [10, 20, 30], "rejected": [40, 50]}, chat_template=_FakeChatTemplate())[0]

    assert set(sample.keys()) == {"input_ids", "attention_mask", "labels", "position_ids"}
    assert sample["input_ids"].tolist() == [10, 20, 30, 40, 50]
    assert sample["position_ids"].tolist() == [0, 1, 2, 0, 1]
    assert sample["attention_mask"].sum().item() == 5
    for v in sample.values():
        assert v.ndim == 1


def test_dpo_plaintext_prompt_masking():
    """Plaintext DPO: prompt tokens masked with IGNORE_INDEX in both chosen and rejected."""
    sample = process_dpo_example({"prompt": "ab", "chosen": "cd", "rejected": "efg"}, tokenizer=_FakeTokenizer())[0]

    chosen_len, rejected_len = 4, 5  # "abcd"=4, "abefg"=5
    assert sample["input_ids"].shape == (chosen_len + rejected_len,)
    assert sample["position_ids"].tolist() == [*range(chosen_len), *range(rejected_len)]
    assert sample["labels"][:2].tolist() == [IGNORE_INDEX, IGNORE_INDEX]
    assert sample["labels"][chosen_len : chosen_len + 2].tolist() == [IGNORE_INDEX, IGNORE_INDEX]


def test_dpo_plaintext_truncation():
    """max_seq_len truncates each sequence independently before concatenation."""
    sample = process_dpo_example({"chosen": "abcdefgh", "rejected": "xyz"}, tokenizer=_FakeTokenizer(), max_seq_len=4)[
        0
    ]

    assert sample["input_ids"].shape == (4 + 3,)
    assert sample["position_ids"].tolist() == [0, 1, 2, 3, 0, 1, 2]


def test_dpo_plaintext_prompt_longer_than_truncation():
    """A prompt longer than max_seq_len must keep labels aligned with input_ids."""
    sample = process_dpo_example(
        {"prompt": "abcdef", "chosen": "gh", "rejected": "ij"}, tokenizer=_FakeTokenizer(), max_seq_len=4
    )[0]

    assert sample["input_ids"].shape == (8,)
    assert sample["labels"].shape == sample["input_ids"].shape
    assert sample["labels"].tolist() == [IGNORE_INDEX] * 8


# ---- MainCollator integration tests ----


def _make_flat_dpo_sample(chosen_ids, rejected_ids):
    c = torch.tensor(chosen_ids, dtype=torch.long)
    r = torch.tensor(rejected_ids, dtype=torch.long)
    return {
        "input_ids": torch.cat([c, r]),
        "attention_mask": torch.ones(len(chosen_ids) + len(rejected_ids), dtype=torch.long),
        "labels": torch.cat([c, r]),
        "position_ids": torch.cat([torch.arange(len(chosen_ids)), torch.arange(len(rejected_ids))]),
    }


def test_dpo_main_collator_sp_disabled(monkeypatch):
    """MainCollator packs flat DPO samples; position_ids resets mark sequence boundaries."""
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))

    s1 = _make_flat_dpo_sample([1, 2, 3], [4, 5, 6])
    s2 = _make_flat_dpo_sample([7, 8], [9, 10])
    s1.update(ds_idx=3, source_name="train/a")
    s2.update(ds_idx=4, source_name="train/b")
    batch = m.MainCollator()([s1, s2])

    assert batch["input_ids"].view(-1).tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert batch["position_ids"].view(-1).tolist() == [0, 1, 2, 0, 1, 2, 0, 1, 0, 1]
    assert batch["cu_seq_lens_q"].tolist() == [0, 3, 6, 8, 10]
    assert batch["ds_idx"].tolist() == [3, 4]
    assert batch["source_name"] == ["train/a", "train/b"]
    assert batch["position_ids"].eq(0).sum().item() == 2 * batch["ds_idx"].numel()


@pytest.mark.parametrize("pad_to_length", [0, 8])
def test_dpo_forward_excludes_fixed_length_tail_padding(pad_to_length):
    from veomni.data.data_collator import MainCollator, PostCollator
    from veomni.trainer.text_dpo_trainer import TextDPOTrainer

    class FixedLogProbModel(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            log_probs = -torch.arange(1, input_ids.numel() + 1, dtype=torch.float32).view_as(input_ids)
            return types.SimpleNamespace(fused_linear_aux=types.SimpleNamespace(log_probs=log_probs))

    trainer = TextDPOTrainer.__new__(TextDPOTrainer)
    trainer.base = types.SimpleNamespace(args=types.SimpleNamespace(dpo_config=None))
    trainer.post_forward = PostCollator()
    batch = MainCollator(pad_to_length=pad_to_length)([_make_flat_dpo_sample([1, 2, 3], [4, 5])])

    chosen, rejected = trainer.concatenated_forward(FixedLogProbModel(), batch)

    torch.testing.assert_close(chosen, torch.tensor([-3.0]))
    torch.testing.assert_close(rejected, torch.tensor([-4.0]))


def test_dpo_supervised_pair_mask_flags_pairs_without_supervised_tokens(monkeypatch):
    """A pair truncated down to prompt tokens only keeps no supervised token."""
    import veomni.data.data_collator as m
    import veomni.trainer.text_dpo_trainer as dpo_trainer
    from veomni.data.data_collator import PostCollator

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))

    unsupervised = _make_flat_dpo_sample([1, 2], [1, 2])
    unsupervised["labels"] = torch.full((4,), IGNORE_INDEX, dtype=torch.long)
    batch = m.MainCollator()([_make_flat_dpo_sample([1, 2, 3], [4, 5]), unsupervised])

    trainer = dpo_trainer.TextDPOTrainer.__new__(dpo_trainer.TextDPOTrainer)
    trainer.post_forward = PostCollator()

    assert trainer.supervised_pair_mask(batch).tolist() == [True, False]


def test_dpo_loss_excludes_pairs_without_supervised_tokens(monkeypatch):
    """An unsupervised pair must not dilute the loss mean or reward_accuracy."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer

    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())

    reference_model = types.SimpleNamespace(parallel_state=object())
    policy_model = types.SimpleNamespace(parallel_state=object())
    policy_chosen = torch.tensor([1.0, 0.0], requires_grad=True)
    policy_rejected = torch.tensor([0.5, 0.0], requires_grad=True)
    reference_chosen = torch.tensor([0.2, 0.2])
    reference_rejected = torch.tensor([0.1, 0.1])

    trainer = dpo_trainer.TextDPOTrainer.__new__(dpo_trainer.TextDPOTrainer)
    trainer.base = types.SimpleNamespace(
        args=types.SimpleNamespace(
            train=types.SimpleNamespace(enable_batch_invariant_mode=False),
            dpo_config=types.SimpleNamespace(
                beta=0.1,
                label_smoothing=0.0,
                loss_type="sigmoid",
                reference_free=False,
            ),
        ),
        model_fwd_context=nullcontext(),
        model_bwd_context=nullcontext(),
        preforward=lambda micro_batch: micro_batch,
    )
    trainer.policy_model = policy_model
    trainer.reference_model = reference_model
    trainer.post_forward = types.SimpleNamespace(compute_seqlens_func=lambda micro_batch: [2, 2, 2, 2])

    def concatenated_forward(model, micro_batch):
        if model is reference_model:
            return reference_chosen, reference_rejected
        return policy_chosen, policy_rejected

    trainer.concatenated_forward = concatenated_forward
    micro_batch = {"labels": torch.tensor([[1, 2, 3, 4, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]])}

    loss, loss_dict = dpo_trainer.TextDPOTrainer.forward_backward_step(trainer, micro_batch)

    expected_losses, expected_chosen_rewards, expected_rejected_rewards = dpo_trainer.TextDPOTrainer.dpo_loss(
        policy_chosen[:1], policy_rejected[:1], reference_chosen[:1], reference_rejected[:1], beta=0.1
    )
    torch.testing.assert_close(loss, expected_losses.mean())
    torch.testing.assert_close(loss_dict["dpo_loss"], expected_losses.mean())
    torch.testing.assert_close(loss_dict["chosen_rewards"], expected_chosen_rewards.mean())
    torch.testing.assert_close(loss_dict["rejected_rewards"], expected_rejected_rewards.mean())
    torch.testing.assert_close(
        loss_dict["reward_accuracy"], (expected_chosen_rewards > expected_rejected_rewards).float().mean()
    )
    assert policy_chosen.grad is not None


def _dpo_policy_model():
    return types.SimpleNamespace(
        parallel_state=object(),
        clip_grad_norm=lambda: 0.0,
        optimizer=types.SimpleNamespace(step=lambda: None, zero_grad=lambda: None),
        lr_scheduler=types.SimpleNamespace(step=lambda: None),
    )


def _bare_dpo_trainer(*, policy_model, reference_model, on_step_end):
    """Minimal ``TextDPOTrainer`` that can run ``train_step`` without models or a mesh."""
    from veomni.trainer import text_dpo_trainer as dpo_trainer

    trainer = dpo_trainer.TextDPOTrainer.__new__(dpo_trainer.TextDPOTrainer)
    trainer.base = types.SimpleNamespace(
        args=types.SimpleNamespace(
            train=types.SimpleNamespace(enable_batch_invariant_mode=False),
            dpo_config=types.SimpleNamespace(
                beta=0.1,
                label_smoothing=0.0,
                loss_type="sigmoid",
                reference_free=False,
            ),
        ),
        model_fwd_context=nullcontext(),
        model_bwd_context=nullcontext(),
        preforward=lambda micro_batch: micro_batch,
        _reset_async_activation_offload_if_enabled=lambda model: None,
        sync_before_train_step=lambda: None,
        model_reshard=lambda *args: None,
        _configure_hsdp_allreduce=lambda *args: None,
    )
    trainer.policy_model = policy_model
    trainer.reference_model = reference_model
    trainer.state = types.SimpleNamespace(global_step=0)
    trainer.on_step_begin = lambda micro_batches=None: None
    trainer.on_step_end = on_step_end
    trainer.post_forward = types.SimpleNamespace(
        compute_seqlens_func=lambda micro_batch: [2] * (micro_batch["labels"].numel() // 2)
    )
    return trainer


def test_dpo_train_step_normalizes_supervised_pairs_across_micro_batches(monkeypatch):
    """Every retained pair weighs the same across the step; masked ones add nothing."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer

    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())

    reference_model = types.SimpleNamespace(parallel_state=object())
    # One (chosen, rejected) log-prob pair per micro batch; the second micro batch
    # also carries the fully masked pair.
    policy_logps = [
        (torch.tensor([1.0], requires_grad=True), torch.tensor([0.5], requires_grad=True)),
        (torch.tensor([0.7, 0.0], requires_grad=True), torch.tensor([0.2, 0.0], requires_grad=True)),
        (torch.tensor([0.0], requires_grad=True), torch.tensor([0.0], requires_grad=True)),
    ]
    reference_logps = [
        (torch.tensor([0.2]), torch.tensor([0.1])),
        (torch.tensor([0.1, 0.05]), torch.tensor([0.05, 0.05])),
        (torch.tensor([0.0]), torch.tensor([0.0])),
    ]

    step_end = {}
    trainer = _bare_dpo_trainer(
        policy_model=_dpo_policy_model(), reference_model=reference_model, on_step_end=step_end.update
    )

    micro_batches = [
        # One supervised pair.
        {"labels": torch.tensor([[1, 2, 3, 4]])},
        # One supervised pair and one pair that lost every supervised token.
        {"labels": torch.tensor([[5, 6, 7, 8, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]])},
        # Fully masked micro batch.
        {"labels": torch.tensor([[IGNORE_INDEX] * 4])},
    ]
    index_by_id = {id(micro_batch): index for index, micro_batch in enumerate(micro_batches)}

    def concatenated_forward(model, micro_batch):
        chosen, rejected = (reference_logps if model is reference_model else policy_logps)[
            index_by_id[id(micro_batch)]
        ]
        return chosen, rejected

    trainer.concatenated_forward = concatenated_forward

    dpo_trainer.TextDPOTrainer.train_step(trainer, iter([micro_batches]))

    # The step divisors must not leak into a later standalone forward pass.
    assert trainer.step_pair_denom is None
    assert trainer.step_backward_denom is None
    expected_chosen = torch.tensor([1.0, 0.7], requires_grad=True)
    expected_rejected = torch.tensor([0.5, 0.2], requires_grad=True)
    expected_losses, expected_chosen_rewards, expected_rejected_rewards = dpo_trainer.TextDPOTrainer.dpo_loss(
        expected_chosen, expected_rejected, torch.tensor([0.2, 0.1]), torch.tensor([0.1, 0.05]), beta=0.1
    )
    # Backward is the global mean over the retained pairs of the step.
    expected_losses.mean().backward()

    torch.testing.assert_close(torch.tensor(step_end["loss"]), expected_losses.mean().detach())
    torch.testing.assert_close(
        torch.tensor(step_end["loss_dict"]["reward_accuracy"]),
        (expected_chosen_rewards > expected_rejected_rewards).float().mean(),
    )
    # Both retained pairs carry the same weight, wherever their micro batch sits.
    torch.testing.assert_close(policy_logps[0][0].grad, expected_chosen.grad[:1])
    torch.testing.assert_close(policy_logps[1][0].grad[:1], expected_chosen.grad[1:])
    torch.testing.assert_close(policy_logps[0][1].grad, expected_rejected.grad[:1])
    torch.testing.assert_close(policy_logps[1][1].grad[:1], expected_rejected.grad[1:])
    # The masked pair and the fully masked micro batch contribute nothing.
    torch.testing.assert_close(policy_logps[1][0].grad[1:], torch.zeros(1))
    torch.testing.assert_close(policy_logps[2][0].grad, torch.zeros(1))


def test_dpo_train_step_gradients_match_across_micro_batch_splits(monkeypatch):
    """The same retained pairs must give the same gradient however many micro batches hold them."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer

    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())
    reference_model = types.SimpleNamespace(parallel_state=object())

    def run(split):
        policy_chosen = torch.tensor([1.0, 0.7], requires_grad=True)
        policy_rejected = torch.tensor([0.5, 0.2], requires_grad=True)
        reference_chosen = torch.tensor([0.2, 0.1])
        reference_rejected = torch.tensor([0.1, 0.05])
        if split == "single":
            # Both retained pairs and one masked pair in one micro batch.
            micro_batches = [
                {
                    "labels": torch.tensor(
                        [[1, 2, 3, 4, 5, 6, 7, 8, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]]
                    )
                }
            ]
            policy_logps = [(torch.cat([policy_chosen, torch.zeros(1)]), torch.cat([policy_rejected, torch.zeros(1)]))]
            reference_logps = [
                (torch.cat([reference_chosen, torch.zeros(1)]), torch.cat([reference_rejected, torch.zeros(1)]))
            ]
        else:
            micro_batches = [
                {"labels": torch.tensor([[1, 2, 3, 4]])},
                {"labels": torch.tensor([[5, 6, 7, 8]])},
                {"labels": torch.tensor([[IGNORE_INDEX] * 4])},
            ]
            policy_logps = [
                (policy_chosen[:1], policy_rejected[:1]),
                (policy_chosen[1:], policy_rejected[1:]),
                (torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)),
            ]
            reference_logps = [
                (reference_chosen[:1], reference_rejected[:1]),
                (reference_chosen[1:], reference_rejected[1:]),
                (torch.zeros(1), torch.zeros(1)),
            ]
        index_by_id = {id(micro_batch): index for index, micro_batch in enumerate(micro_batches)}
        step_end = {}
        trainer = _bare_dpo_trainer(
            policy_model=_dpo_policy_model(), reference_model=reference_model, on_step_end=step_end.update
        )
        trainer.concatenated_forward = lambda model, micro_batch: (
            reference_logps if model is reference_model else policy_logps
        )[index_by_id[id(micro_batch)]]

        dpo_trainer.TextDPOTrainer.train_step(trainer, iter([micro_batches]))

        return policy_chosen.grad.detach().clone(), policy_rejected.grad.detach().clone(), step_end

    single_chosen, single_rejected, single_end = run("single")
    split_chosen, split_rejected, split_end = run("split")

    torch.testing.assert_close(split_chosen, single_chosen)
    torch.testing.assert_close(split_rejected, single_rejected)
    torch.testing.assert_close(torch.tensor(split_end["loss"]), torch.tensor(single_end["loss"]))


def test_dpo_train_step_dp_gradients_match_single_rank_reference(monkeypatch):
    """Averaging two ranks' gradients equals the single-rank mean over all retained pairs."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer

    pair_a = (1.0, 0.5, 0.2, 0.1)
    pair_b = (0.7, 0.2, 0.1, 0.05)
    pair_c = (0.4, 0.3, 0.2, 0.15)

    def run_rank(pairs, remote_pairs, dp_size, sp_enabled=False):
        parallel_state = types.SimpleNamespace(
            sp_enabled=sp_enabled,
            sp_size=2 if sp_enabled else 1,
            sp_rank=0,
            sp_group=None,
            dp_size=dp_size,
            dp_group=object() if dp_size > 1 else None,
        )
        monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: parallel_state)
        monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())
        monkeypatch.setattr(dpo_trainer, "gather_outputs", lambda tensor, **kwargs: tensor)
        monkeypatch.setattr(
            dpo_trainer,
            "dist",
            types.SimpleNamespace(is_available=lambda: dp_size > 1, is_initialized=lambda: dp_size > 1),
        )
        monkeypatch.setattr(dpo_trainer, "all_reduce", lambda value, op="mean", group=None: value + remote_pairs)
        reference_model = types.SimpleNamespace(parallel_state=object())
        policy_chosen = torch.tensor([pair[0] for pair in pairs], requires_grad=True)
        policy_rejected = torch.tensor([pair[1] for pair in pairs], requires_grad=True)
        reference_chosen = torch.tensor([pair[2] for pair in pairs])
        reference_rejected = torch.tensor([pair[3] for pair in pairs])
        micro_batch = {"labels": torch.tensor([[1, 2, 3, 4]] * len(pairs))}
        trainer = _bare_dpo_trainer(
            policy_model=_dpo_policy_model(), reference_model=reference_model, on_step_end=lambda **kwargs: None
        )
        trainer.concatenated_forward = lambda model, batch: (
            (reference_chosen, reference_rejected) if model is reference_model else (policy_chosen, policy_rejected)
        )

        dpo_trainer.TextDPOTrainer.train_step(trainer, iter([[micro_batch]]))

        return policy_chosen.grad.detach().clone(), policy_rejected.grad.detach().clone()

    rank0_chosen, rank0_rejected = run_rank([pair_a, pair_b], remote_pairs=1, dp_size=2)
    rank1_chosen, rank1_rejected = run_rank([pair_c], remote_pairs=2, dp_size=2)
    reference_chosen, reference_rejected = run_rank([pair_a, pair_b, pair_c], remote_pairs=0, dp_size=1)

    # The data-parallel gradient reduction averages across the two ranks.
    averaged_chosen = torch.cat([rank0_chosen, rank1_chosen]) / 2
    averaged_rejected = torch.cat([rank0_rejected, rank1_rejected]) / 2
    torch.testing.assert_close(averaged_chosen, reference_chosen)
    torch.testing.assert_close(averaged_rejected, reference_rejected)

    # DPO computes the same gathered loss on every SP rank, so an SP-enabled step
    # must not add another scale factor.
    sp_rank0_chosen, sp_rank0_rejected = run_rank([pair_a, pair_b], remote_pairs=1, dp_size=2, sp_enabled=True)
    sp_rank1_chosen, sp_rank1_rejected = run_rank([pair_c], remote_pairs=2, dp_size=2, sp_enabled=True)
    torch.testing.assert_close(torch.cat([sp_rank0_chosen, sp_rank1_chosen]) / 2, reference_chosen)
    torch.testing.assert_close(torch.cat([sp_rank0_rejected, sp_rank1_rejected]) / 2, reference_rejected)


def test_dpo_train_step_normalizes_supervised_pairs_across_data_parallel_ranks(monkeypatch):
    """A rank that retains fewer pairs must not up-weight them."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer

    dp_group = object()
    parallel_state = types.SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, dp_size=2, dp_group=dp_group)
    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())
    monkeypatch.setattr(
        dpo_trainer, "dist", types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True)
    )
    reductions = []

    def fake_all_reduce(value, op="mean", group=None):
        reductions.append((value, op, group))
        # The other rank retains a single pair.
        return value + 1

    monkeypatch.setattr(dpo_trainer, "all_reduce", fake_all_reduce)

    reference_model = types.SimpleNamespace(parallel_state=object())
    policy_chosen = torch.tensor([1.0, 0.7, 0.0], requires_grad=True)
    policy_rejected = torch.tensor([0.5, 0.2, 0.0], requires_grad=True)
    reference_chosen = torch.tensor([0.2, 0.1, 0.0])
    reference_rejected = torch.tensor([0.1, 0.05, 0.0])

    step_end = {}
    trainer = _bare_dpo_trainer(
        policy_model=_dpo_policy_model(), reference_model=reference_model, on_step_end=step_end.update
    )
    trainer.concatenated_forward = lambda model, micro_batch: (
        (reference_chosen, reference_rejected) if model is reference_model else (policy_chosen, policy_rejected)
    )
    # Two supervised pairs and one pair that lost every supervised token.
    micro_batch = {
        "labels": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]])
    }

    dpo_trainer.TextDPOTrainer.train_step(trainer, iter([[micro_batch]]))

    # Two retained pairs here plus one on the other rank: after the data-parallel
    # gradient average every retained pair weighs 1 / 3.
    assert reductions == [(2, "sum", dp_group)]
    expected_chosen = torch.tensor([1.0, 0.7], requires_grad=True)
    expected_rejected = torch.tensor([0.5, 0.2], requires_grad=True)
    expected_losses, _, _ = dpo_trainer.TextDPOTrainer.dpo_loss(
        expected_chosen, expected_rejected, reference_chosen[:2], reference_rejected[:2], beta=0.1
    )
    (2 / 3 * expected_losses.sum()).backward()

    torch.testing.assert_close(torch.tensor(step_end["loss"]), 2 / 3 * expected_losses.sum().detach())
    torch.testing.assert_close(policy_chosen.grad[:2], expected_chosen.grad)
    torch.testing.assert_close(policy_rejected.grad[:2], expected_rejected.grad)
    torch.testing.assert_close(policy_chosen.grad[2:], torch.zeros(1))


def test_dpo_main_collator_sp_enabled(monkeypatch):
    """MainCollator packs and SP-slices flat DPO samples."""
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=True, sp_size=2, sp_rank=0))

    batch = m.MainCollator()([_make_flat_dpo_sample([1, 2, 3, 4], [5, 6, 7, 8])])
    assert batch["input_ids"].view(-1).shape[0] == 4  # 8 tokens / sp_size=2
