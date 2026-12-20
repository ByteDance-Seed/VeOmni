"""Gloo distributed checks for DPO gradient normalization across DP/SP ranks."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.trainer import text_dpo_trainer as dpo_trainer


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _PolicyModel:
    """Minimal model whose log-probs depend on a shared trainable parameter."""

    def __init__(self, p, reduce_group, reduce_size):
        self.p = p
        self.parallel_state = object()
        self._reduce_group = reduce_group
        self._reduce_size = reduce_size
        self.captured_grad = None
        self.optimizer = SimpleNamespace(step=self._step, zero_grad=self._zero_grad)
        self.lr_scheduler = SimpleNamespace(step=lambda: None)

    def __call__(self, input_ids=None, **kwargs):
        tokens = input_ids.to(torch.float32).reshape(-1)
        log_probs = (self.p * tokens * 0.1).view(1, -1)
        return SimpleNamespace(fused_linear_aux=SimpleNamespace(log_probs=log_probs))

    def clip_grad_norm(self):
        return 0.0

    def _step(self):
        # Emulate the framework's data/sequence-parallel gradient average.
        grad = self.p.grad.detach().clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=self._reduce_group)
        grad /= self._reduce_size
        self.captured_grad = grad

    def _zero_grad(self):
        self.p.grad = None


def _make_trainer(policy_model, reference_model):
    trainer = dpo_trainer.TextDPOTrainer.__new__(dpo_trainer.TextDPOTrainer)
    trainer.base = SimpleNamespace(
        args=SimpleNamespace(
            train=SimpleNamespace(enable_batch_invariant_mode=False),
            dpo_config=SimpleNamespace(
                beta=0.1,
                label_smoothing=0.0,
                loss_type="sigmoid",
                reference_free=False,
                average_log_prob=False,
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
    trainer.state = SimpleNamespace(global_step=0)
    trainer.on_step_begin = lambda micro_batches=None: None
    trainer.on_step_end = lambda **kwargs: None
    return trainer


def _expected_dp_grad():
    p = torch.tensor(0.3, requires_grad=True)
    chosen = torch.tensor([1.0, 0.7, 0.4])
    rejected = torch.tensor([0.5, 0.2, 0.3])
    ref_chosen = torch.tensor([0.2, 0.1, 0.2])
    ref_rejected = torch.tensor([0.1, 0.05, 0.15])
    losses, _, _ = dpo_trainer.TextDPOTrainer.dpo_loss(p * chosen, p * rejected, ref_chosen, ref_rejected, beta=0.1)
    losses.mean().backward()
    return p.grad.detach()


def _expected_sp_grad():
    p = torch.tensor(0.3, requires_grad=True)
    features = torch.arange(1, 9, dtype=torch.float32) * 0.1
    # SP-on segments keep the first token of each two-token segment supervised.
    chosen = torch.stack([features[0], features[4]])
    rejected = torch.stack([features[2], features[6]])
    ref_chosen = 0.2 * chosen
    ref_rejected = 0.2 * rejected
    losses, _, _ = dpo_trainer.TextDPOTrainer.dpo_loss(p * chosen, p * rejected, ref_chosen, ref_rejected, beta=0.1)
    losses.mean().backward()
    return p.grad.detach()


def _run_dp_rank(rank, world_size):
    p = torch.tensor(0.3, requires_grad=True)
    policy_model = _PolicyModel(p, dist.group.WORLD, world_size)
    reference_model = _PolicyModel(torch.tensor(0.2), dist.group.WORLD, 1)
    parallel_state = SimpleNamespace(
        sp_enabled=False, sp_size=1, sp_rank=0, dp_size=world_size, dp_group=dist.group.WORLD
    )

    if rank == 0:
        chosen = torch.tensor([1.0, 0.7])
        rejected = torch.tensor([0.5, 0.2])
        ref_chosen = torch.tensor([0.2, 0.1])
        ref_rejected = torch.tensor([0.1, 0.05])
        micro_batch = {
            "labels": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]),
            "cu_seq_lens_q": torch.tensor([0, 2, 4, 6, 8]),
        }
    else:
        chosen = torch.tensor([0.4])
        rejected = torch.tensor([0.3])
        ref_chosen = torch.tensor([0.2])
        ref_rejected = torch.tensor([0.15])
        micro_batch = {
            "labels": torch.tensor([[1, 2, 3, 4]]),
            "cu_seq_lens_q": torch.tensor([0, 2, 4]),
        }

    trainer = _make_trainer(policy_model, reference_model)
    trainer.concatenated_forward = lambda model, batch: (
        (ref_chosen, ref_rejected) if model is reference_model else (p * chosen, p * rejected)
    )
    with patch.object(dpo_trainer, "get_parallel_state", return_value=parallel_state):
        dpo_trainer.TextDPOTrainer.train_step(trainer, iter([[micro_batch]]))
    return policy_model.captured_grad


def _run_sp_rank(rank, world_size):
    p = torch.tensor(0.3, requires_grad=True)
    policy_model = _PolicyModel(p, dist.group.WORLD, world_size)
    reference_model = _PolicyModel(torch.tensor(0.2), dist.group.WORLD, 1)
    parallel_state = SimpleNamespace(
        sp_enabled=True,
        sp_size=world_size,
        sp_rank=rank,
        sp_group=dist.group.WORLD,
        dp_size=1,
        dp_group=None,
    )
    local_ids = torch.tensor([[1, 2, 3, 4]]) if rank == 0 else torch.tensor([[5, 6, 7, 8]])
    micro_batch = {
        "input_ids": local_ids,
        "labels": local_ids.clone(),
        "cu_seq_lens_q": torch.tensor([0, 2, 4, 6, 8]),
    }
    trainer = _make_trainer(policy_model, reference_model)
    with patch.object(dpo_trainer, "get_parallel_state", return_value=parallel_state):
        dpo_trainer.TextDPOTrainer.train_step(trainer, iter([[micro_batch]]))
    return policy_model.captured_grad


def _dpo_distributed_worker(rank, world_size, rendezvous):
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size)
    try:
        with (
            patch.object(dpo_trainer, "use_parallel_state", lambda _: nullcontext()),
            patch("veomni.utils.dist_utils.get_device_type", return_value="cpu"),
        ):
            dp_grad = _run_dp_rank(rank, world_size)
            sp_grad = _run_sp_rank(rank, world_size)
        torch.testing.assert_close(dp_grad, _expected_dp_grad(), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(sp_grad, _expected_sp_grad(), atol=1e-6, rtol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
def test_dpo_gradients_match_single_rank_retained_pair_mean(tmp_path):
    """DP and SP sharded DPO gradients equal the single-rank mean over retained pairs."""
    mp.start_processes(
        _dpo_distributed_worker,
        args=(2, str(tmp_path / "rdzv")),
        nprocs=2,
        join=True,
        start_method="fork",
    )
