# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Focused unit tests for VeOmniRLTrainer lifecycle, roles, data packing, export, and grad-sync contracts."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.rl import (
    RLMicroBatchPrefetcher,
    RLMicroBatchPreprocessor,
    RLRuntimeConfig,
    RLStepResult,
    compute_alignment_factor,
    compute_pad_size,
    export_hf_weights,
    pack_and_pad_rl_inputs,
    resolve_vlm_token_ids,
    strip_rl_padding,
)
from veomni.trainer import rl_trainer as rl_trainer_mod
from veomni.trainer.rl_trainer import VeOmniRLTrainer
from veomni.utils.moe_router_replay import maybe_replay_indices


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _ToyRouter(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.top_k = top_k
        self.router_jitter_noise = 0.05
        self.drop_tokens = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.gate(x)
        top_vals, top_idx = torch.topk(scores, k=self.top_k, dim=-1)
        return top_vals, maybe_replay_indices(self, scores, top_idx)


class _ToyBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_experts: int = 4, top_k: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.routers = nn.ModuleList([_ToyRouter(hidden_size, num_experts, top_k) for _ in range(2)])
        self.experts = nn.ModuleList([nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_experts)])
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        del kwargs
        h = self.embed(input_ids)
        b, s, d = h.shape
        flat = h.reshape(-1, d)
        for router in self.routers:
            _, top_idx = router(flat)
            acc = torch.zeros_like(flat)
            for k in range(top_idx.shape[-1]):
                for e_idx, expert in enumerate(self.experts):
                    mask = (top_idx[:, k] == e_idx).unsqueeze(-1).to(flat.dtype)
                    acc = acc + mask * expert(flat)
            flat = flat + 0.1 * acc
        return SimpleNamespace(last_hidden_state=self.norm(flat.reshape(b, s, d)))


class _ToyCausalLMWithMTP(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            model_type="toy_moe_rl",
            output_router_logits=True,
            router_aux_loss_coef=0.02,
            use_cache=True,
            moe_token_drop=True,
            image_token_id=28,
            video_token_id=29,
        )
        self.model = _ToyBackbone(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.mtp_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_mtp_auxiliary_module_fqns(self) -> list[str]:
        return ["mtp_head"]


def _make_batches(num_steps: int = 2, vocab_size: int = 32, seq_len: int = 10) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(1234)
    batches = []
    for _ in range(num_steps):
        ids = torch.randint(1, vocab_size - 4, (1, seq_len), generator=gen)
        adv = torch.randn((1, seq_len), generator=gen)
        mask = torch.ones((1, seq_len), dtype=torch.float32)
        mask[:, :3] = 0.0
        batches.append({"input_ids": ids, "advantages": adv, "response_mask": mask})
    return batches


def test_rl_trainer_fused_vs_eager_parity_and_skip_mtp():
    torch.manual_seed(42)
    m_fused = _ToyCausalLMWithMTP()
    m_eager = _ToyCausalLMWithMTP()
    m_eager.load_state_dict(m_fused.state_dict())

    t_fused = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(
            role="actor",
            use_fused_policy_head=True,
            chunk_logprobs_size=4,
            skip_mtp=True,
            enforce_moe_rl_invariants=True,
        ),
        model=m_fused,
        device="cpu",
        parallelize=False,
    )
    t_eager = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(
            role="actor",
            use_fused_policy_head=False,
            skip_mtp=True,
            enforce_moe_rl_invariants=True,
        ),
        model=m_eager,
        device="cpu",
        parallelize=False,
    )
    assert t_fused.isolated_mtp_fqns == ["mtp_head"]
    assert all(not p.requires_grad for p in m_fused.mtp_head.parameters())
    assert m_fused.config.use_cache is False

    def _loss(out, ctx):
        lp = out["log_probs"]
        m = ctx["response_mask"]
        return -(lp * ctx["advantages"] * m).sum() / m.sum().clamp_min(1.0)

    for batch in _make_batches(num_steps=2):
        r_f = t_fused.train_minibatch([(batch, {}, batch)], loss_fn=_loss, max_grad_norm=1.0)
        r_e = t_eager.train_minibatch([(batch, {}, batch)], loss_fn=_loss, max_grad_norm=1.0)
        assert isinstance(r_f, RLStepResult)
        torch.testing.assert_close(torch.tensor(r_f.grad_norm), torch.tensor(r_e.grad_norm), atol=1e-4, rtol=1e-4)
    for (n1, p1), (n2, p2) in zip(m_fused.named_parameters(), m_eager.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p1.detach(), p2.detach(), atol=1e-4, rtol=1e-4)


def test_rl_roles_ref_and_critic():
    torch.manual_seed(3)
    batch = _make_batches(num_steps=1)[0]

    m_ref = _ToyCausalLMWithMTP()
    ref_trainer = VeOmniRLTrainer(rl_config=RLRuntimeConfig(role="ref"), model=m_ref, device="cpu", parallelize=False)
    assert ref_trainer.optimizer is None
    assert all(not p.requires_grad for p in m_ref.parameters())
    with ref_trainer.eval_mode():
        out = ref_trainer.forward_micro_batch(batch)
    assert out["log_probs"].shape == (1, 10) and not out["log_probs"].requires_grad

    m_critic = _ToyCausalLMWithMTP()
    critic_trainer = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(role="critic", value_head_num_heads=2),
        model=m_critic,
        device="cpu",
        parallelize=False,
    )
    out_c = critic_trainer.forward_micro_batch(batch)
    assert out_c["values"].shape == (1, 10, 2)


def test_rl_data_sp_fp8_alignment_and_dynamic_vlm_masks():
    assert compute_alignment_factor(sp_size=4, enable_fp8=True, fp8_alignment=16) == 16
    assert compute_alignment_factor(sp_size=6, enable_fp8=True, fp8_alignment=16) == 48
    assert compute_pad_size(17, sp_size=4, enable_fp8=True, fp8_alignment=16) == 15

    cfg = SimpleNamespace(text_config=SimpleNamespace(image_token_id=28, video_token_id=29))
    assert resolve_vlm_token_ids(cfg) == (28, 29)

    ids = torch.tensor([[1, 28, 3, 4, 0], [5, 29, 7, 0, 0]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.long)
    prepared, meta = pack_and_pad_rl_inputs(
        ids, attention_mask=mask, model_config=cfg, sp_size=1, enable_fp8=True, fp8_alignment=16
    )
    assert (meta.orig_total_tokens, meta.padded_total_tokens, meta.pad_size) == (7, 16, 9)
    assert prepared["input_ids"].shape == (1, 16)
    assert int(prepared["image_mask"].sum().item()) == 1
    assert int(prepared["video_mask"].sum().item()) == 1
    assert strip_rl_padding(prepared["input_ids"], meta, seq_dim=-1).shape == (1, 7)


def test_minibatch_checkpoint_export_and_prefetch_lifecycle(tmp_path):
    torch.manual_seed(11)
    model = _ToyCausalLMWithMTP()
    trainer = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(role="actor", use_fused_policy_head=False),
        model=model,
        device="cpu",
        parallelize=False,
    )
    assert isinstance(trainer.build_preprocessor(), RLMicroBatchPreprocessor)

    batches = _make_batches(num_steps=2)
    triples = [(b, {}, b) for b in batches]
    with trainer.eval_mode():
        ref_lps = trainer.forward_minibatch(triples, lambda out, _ctx: out["log_probs"].detach())
    assert len(ref_lps) == 2 and ref_lps[0].shape == (1, 10)

    prefetcher = trainer.build_prefetcher()
    assert isinstance(prefetcher, RLMicroBatchPrefetcher)

    def _loss(out, ctx):
        return -(out["log_probs"] * ctx["response_mask"]).mean()

    with trainer.train_mode(), prefetcher.start(batches) as (stream, release):
        res = trainer.train_minibatch(stream, loss_fn=_loss, release=release, max_grad_norm=1.0)
        assert res.grad_norm > 0.0
        trainer.lr_scheduler_step()

    ckpt_dir = tmp_path / "ckpt"
    trainer.save_checkpoint(ckpt_dir, extra_state={"step": 1})
    orig_w = model.lm_head.weight.detach().clone()
    with torch.no_grad():
        model.lm_head.weight.zero_()
    extra = trainer.load_checkpoint(ckpt_dir)
    assert extra["step"] == 1
    torch.testing.assert_close(model.lm_head.weight.detach(), orig_w)

    exported = dict(export_hf_weights(model, dtype=torch.float32))
    assert "lm_head.weight" in exported and "mtp_head.weight" in exported


def test_parallelized_optimizer_step_always_syncs_grads_even_with_zero_clip(tmp_path):
    torch.manual_seed(7)
    model = _ToyCausalLMWithMTP()
    trainer = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(role="actor", use_fused_policy_head=False),
        model=model,
        device="cpu",
        parallelize=False,
    )
    batch = _make_batches(num_steps=1)[0]
    out = trainer.forward_micro_batch(batch)
    (-out["log_probs"].mean()).backward()

    # Even with max_grad_norm=0.0, parallelized models must still invoke
    # veomni_clip_grad_norm inside the named parallel-state scope so DDP+SP
    # dp_sp gradient sync is never skipped.
    with (
        mock.patch.object(trainer, "_should_parallelize", return_value=True),
        mock.patch.object(rl_trainer_mod, "use_parallel_state", return_value=mock.MagicMock()) as ps_mock,
        mock.patch.object(rl_trainer_mod, "veomni_clip_grad_norm", return_value=torch.tensor(0.5)) as clip_mock,
    ):
        step_out = trainer.optimizer_step(max_grad_norm=0.0)
    ps_mock.assert_called_once_with(trainer.parallel_state_name)
    clip_mock.assert_called_once_with(model, 0.0)
    assert step_out["grad_norm"] == pytest.approx(0.5)

    # Verify RLRuntimeConfig YAML round-trip.
    yaml_path = tmp_path / "rl_runtime.yaml"
    yaml_path.write_text("role: actor\nuse_fused_policy_head: true\nchunk_logprobs_size: 512\nskip_mtp: true\n")
    cfg = RLRuntimeConfig.from_yaml(yaml_path)
    assert (cfg.role, cfg.use_fused_policy_head, cfg.chunk_logprobs_size, cfg.skip_mtp) == ("actor", True, 512, True)
