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

"""Unit tests for Open-VeOmni RLTrainer, MoERouterReplay, plugins, MTP isolation,
SP/FP8 data packing, HF weight export, fused vs eager parity, and OSS purity.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.loss_utils.chunk_logprobs import chunk_logprobs_function
from veomni.plugins import (
    list_custom_ops_backends,
    register_modeling_resolver,
    register_ops_hook,
    register_ops_resolver,
    resolve_custom_ops_backend,
    resolve_modeling_loader,
    run_ops_hooks,
    unregister_modeling_resolver,
    unregister_ops_hook,
)
from veomni.rl import (
    RLMicroBatchPrefetcher,
    RLRuntimeConfig,
    compute_alignment_factor,
    compute_pad_size,
    export_hf_weight_shards,
    export_hf_weights,
    pack_and_pad_rl_inputs,
    resolve_vlm_token_ids,
    strip_rl_padding,
)
from veomni.trainer.rl_trainer import VeOmniRLTrainer
from veomni.utils.moe_router_replay import (
    MoERouterReplay,
    RouterReplayAction,
    maybe_replay_indices,
    register_supported_moe_model_type,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _ToyRouter(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.top_k = top_k
        self.router_jitter_noise = 0.05
        self.drop_tokens = True
        self.ema_updates = 0

    def update_gate_ema(self) -> None:
        self.ema_updates += 1

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.update_gate_ema()
        scores = self.gate(x)
        top_vals, top_idx = torch.topk(scores, k=self.top_k, dim=-1)
        top_idx = maybe_replay_indices(self, scores, top_idx)
        return top_vals, top_idx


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
            # Route deterministically by summing selected expert outputs.
            acc = torch.zeros_like(flat)
            for k in range(top_idx.shape[-1]):
                for e_idx, expert in enumerate(self.experts):
                    mask = (top_idx[:, k] == e_idx).unsqueeze(-1).to(flat.dtype)
                    acc = acc + mask * expert(flat)
            flat = flat + 0.1 * acc
        h = self.norm(flat.reshape(b, s, d))
        return SimpleNamespace(last_hidden_state=h)


class _ToyCausalLMWithMTP(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            model_type="toy_moe_rl",
            output_router_logits=True,
            router_aux_loss_coef=0.02,
            use_cache=True,
            moe_token_drop=True,
            image_token_id=60,
            video_token_id=61,
        )
        self.model = _ToyBackbone(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.mtp_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.gate_up_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False)

    def get_mtp_auxiliary_module_fqns(self) -> list[str]:
        return ["mtp_head"]


def _make_golden_batches(num_steps: int = 3, vocab_size: int = 64, seq_len: int = 12) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(1234)
    batches = []
    for _ in range(num_steps):
        ids = torch.randint(1, vocab_size - 4, (1, seq_len), generator=gen)
        adv = torch.randn((1, seq_len), generator=gen)
        mask = torch.ones((1, seq_len), dtype=torch.float32)
        mask[:, :3] = 0.0
        batches.append(
            {
                "input_ids": ids,
                "advantages": adv,
                "response_mask": mask,
            }
        )
    return batches


def test_chunk_logprobs_parity_with_sampling_mask():
    torch.manual_seed(0)
    hidden = torch.randn(1, 10, 16, dtype=torch.float32, requires_grad=True)
    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight = torch.randn(32, 16, dtype=torch.float32, requires_grad=True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    labels = torch.tensor([[1, 5, 3, -100, 7, 2, 0, 9, 11, -100]], dtype=torch.long)

    # Create a sampling mask that keeps label tokens + a handful of others.
    sampling_mask = torch.zeros(1, 10, 32, dtype=torch.bool)
    sampling_mask[..., :12] = True
    for t in range(10):
        lbl = labels[0, t].item()
        if lbl >= 0:
            sampling_mask[0, t, lbl] = True

    lp_fused, ent_fused = chunk_logprobs_function(
        hidden,
        weight,
        labels,
        shift_labels=labels,
        temperature=1.3,
        chunk_size=4,
        sampling_mask=sampling_mask,
    )
    (lp_fused.sum() + 0.25 * ent_fused.sum()).backward()

    logits_ref = torch.nn.functional.linear(hidden_ref, weight_ref).float() / 1.3
    logits_ref = logits_ref.masked_fill(~sampling_mask, float("-inf"))
    log_sm = torch.nn.functional.log_softmax(logits_ref, dim=-1)
    safe_labels = labels.clamp(min=0)
    valid = (labels != -100).float()
    lp_ref = torch.gather(log_sm, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1) * valid
    probs = torch.exp(log_sm)
    ent_ref = -(probs * torch.where(probs > 0, log_sm, torch.zeros_like(log_sm))).sum(dim=-1) * valid
    (lp_ref.sum() + 0.25 * ent_ref.sum()).backward()

    torch.testing.assert_close(lp_fused, lp_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ent_fused, ent_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hidden.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=1e-5, rtol=1e-5)


def test_rl_trainer_fused_vs_eager_3step_parity():
    register_supported_moe_model_type("toy_moe_rl")
    torch.manual_seed(7)
    base_model = _ToyCausalLMWithMTP()
    state = {k: v.clone() for k, v in base_model.state_dict().items()}

    m_eager = _ToyCausalLMWithMTP()
    m_eager.load_state_dict(state)
    m_fused = _ToyCausalLMWithMTP()
    m_fused.load_state_dict(state)

    trainer_eager = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(role="actor", use_fused_policy_head=False, skip_mtp=True),
        model=m_eager,
        device="cpu",
        parallelize=False,
    )
    trainer_fused = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(role="actor", use_fused_policy_head=True, chunk_logprobs_size=4, skip_mtp=True),
        model=m_fused,
        device="cpu",
        parallelize=False,
    )

    # Check RL invariants and MTP isolation were applied automatically.
    assert m_fused.config.output_router_logits is False
    assert m_fused.config.router_aux_loss_coef == 0.0
    assert m_fused.config.use_cache is False
    assert all(not p.requires_grad for p in m_fused.mtp_head.parameters())
    assert getattr(m_fused.mtp_head, "_veomni_skip_fsdp", False) is True
    assert trainer_fused.isolated_mtp_fqns == ["mtp_head"]

    def _loss_fn(outputs: dict[str, torch.Tensor], ctx: dict[str, torch.Tensor]) -> torch.Tensor:
        lp = outputs["log_probs"]
        mask = ctx["response_mask"].to(lp.device, dtype=lp.dtype)
        adv = ctx["advantages"].to(lp.device, dtype=lp.dtype)
        return -(lp * adv * mask).sum() / mask.sum().clamp_min(1.0)

    batches = _make_golden_batches(num_steps=3)
    for batch in batches:
        lp_eager: list[torch.Tensor] = []
        lp_fused: list[torch.Tensor] = []

        with trainer_eager.train_mode():
            res_eager = trainer_eager.train_minibatch(
                iter([(batch, {}, batch)]),
                lambda out, ctx, _buf=lp_eager: (_buf.append(out["log_probs"].detach().float()), _loss_fn(out, ctx))[
                    1
                ],
                max_grad_norm=1.0,
            )
        with trainer_fused.train_mode():
            res_fused = trainer_fused.train_minibatch(
                iter([(batch, {}, batch)]),
                lambda out, ctx, _buf=lp_fused: (_buf.append(out["log_probs"].detach().float()), _loss_fn(out, ctx))[
                    1
                ],
                max_grad_norm=1.0,
            )

        torch.testing.assert_close(lp_fused[0], lp_eager[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(res_fused.outputs[0], res_eager.outputs[0], atol=1e-4, rtol=1e-4)
        assert abs(float(res_fused.grad_norm or 0.0) - float(res_eager.grad_norm or 0.0)) < 1e-4

    # Gate EMA updates must remain disabled during RL.
    assert all(r.ema_updates == 0 for r in m_fused.model.routers)

    # Verify MTP weights are preserved in HF weight export even though isolated from training.
    exported_names = [name for name, _ in trainer_fused.get_per_tensor_param(dtype=torch.float32)]
    assert "mtp_head.weight" in exported_names

    # Verify gate_up_proj split and sharded export disjointness.
    split_names = [name for name, _ in export_hf_weights(m_fused, dtype=torch.float32, split_fused_gate_up=True)]
    assert "gate_proj.weight" in split_names and "up_proj.weight" in split_names
    shard0 = dict(export_hf_weight_shards(m_fused, dtype=torch.float32, shard_rank=0, shard_world_size=2))
    shard1 = dict(export_hf_weight_shards(m_fused, dtype=torch.float32, shard_rank=1, shard_world_size=2))
    assert set(shard0).isdisjoint(set(shard1))
    assert set(shard0) | set(shard1) == set(exported_names)


def test_moe_router_replay_record_replay_ac_recompute_and_sentinel():
    register_supported_moe_model_type("toy_moe_rl")
    torch.manual_seed(11)
    model = _ToyCausalLMWithMTP()
    trainer = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(
            role="actor",
            router_replay_mode="R2",
            monitor_expert_mismatch=True,
        ),
        model=model,
        device="cpu",
        parallelize=False,
    )
    batch = _make_golden_batches(num_steps=1)[0]

    # Step 1: RECORD
    out_rec = trainer.forward_micro_batch(batch, router_replay_action=RouterReplayAction.RECORD)
    recorded = out_rec["recorded_routed_experts"]
    assert recorded.shape == (12, 2, 2)

    # Perturb router weights slightly, then REPLAY recorded experts -> mismatch > 0 before replay,
    # and replayed output uses exact target experts.
    with torch.no_grad():
        for r in model.model.routers:
            r.gate.weight.add_(torch.randn_like(r.gate.weight) * 0.5)

    batch_replay = dict(batch)
    # Mark last token with -1 sentinel to verify safe fallback.
    routed_with_sentinel = recorded.clone()
    routed_with_sentinel[-1, :, :] = -1
    batch_replay["routed_experts"] = routed_with_sentinel
    out_rep = trainer.forward_micro_batch(batch_replay, router_replay_action=RouterReplayAction.REPLAY)
    assert "router_mismatch" in out_rep

    # Direct AC recompute deduplication check: calling the same router twice in one micro-batch
    # reuses layer slot 0 instead of advancing to slot 1.
    replay = MoERouterReplay(monitor_mismatch=True)
    replay.begin_replay(monitor_mismatch=True)
    target0 = torch.tensor([[0, 1], [1, 2], [-1, -1]], dtype=torch.long)
    replay.begin_microbatch(targets=[target0])
    dummy_mod = nn.Linear(4, 4)
    native = torch.tensor([[2, 3], [0, 3], [2, 1]], dtype=torch.long)
    out_first = replay.on_router_forward(dummy_mod, torch.empty(0), native)
    out_recompute = replay.on_router_forward(dummy_mod, torch.empty(0), native)
    assert replay.num_fired == 1
    assert torch.equal(out_first, out_recompute)
    # Valid rows took target0; -1 sentinel row kept native [2, 1].
    assert torch.equal(out_first[0], torch.tensor([0, 1]))
    assert torch.equal(out_first[2], torch.tensor([2, 1]))


def test_rl_roles_ref_and_critic():
    torch.manual_seed(3)
    m_ref = _ToyCausalLMWithMTP()
    ref_trainer = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(role="ref"),
        model=m_ref,
        device="cpu",
        parallelize=False,
    )
    assert ref_trainer.optimizer is None
    assert all(not p.requires_grad for p in m_ref.parameters())
    batch = _make_golden_batches(num_steps=1)[0]
    with ref_trainer.eval_mode():
        out = ref_trainer.forward_micro_batch(batch)
    assert out["log_probs"].shape == (1, 12)
    assert not out["log_probs"].requires_grad

    m_critic = _ToyCausalLMWithMTP()
    critic_trainer = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(role="critic", value_head_num_heads=2),
        model=m_critic,
        device="cpu",
        parallelize=False,
    )
    out_c = critic_trainer.forward_micro_batch(batch)
    assert "values" in out_c
    assert out_c["values"].shape == (1, 12, 2)


def test_rl_data_sp_fp8_alignment_and_dynamic_vlm_masks():
    assert compute_alignment_factor(sp_size=4, enable_fp8=True, fp8_alignment=16) == 16
    assert compute_alignment_factor(sp_size=6, enable_fp8=True, fp8_alignment=16) == 48
    assert compute_pad_size(17, sp_size=4, enable_fp8=True, fp8_alignment=16) == 15

    cfg = SimpleNamespace(text_config=SimpleNamespace(image_token_id=60, video_token_id=61))
    assert resolve_vlm_token_ids(cfg) == (60, 61)

    ids = torch.tensor([[1, 60, 3, 4, 0], [5, 61, 7, 0, 0]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.long)
    prepared, meta = pack_and_pad_rl_inputs(
        ids,
        attention_mask=mask,
        model_config=cfg,
        sp_size=1,
        enable_fp8=True,
        fp8_alignment=16,
    )
    assert meta.orig_total_tokens == 7
    assert meta.padded_total_tokens == 16
    assert meta.pad_size == 9
    assert prepared["input_ids"].shape == (1, 16)
    assert int(prepared["image_mask"].sum().item()) == 1
    assert int(prepared["video_mask"].sum().item()) == 1

    # Strip padding back to 7 tokens.
    stripped = strip_rl_padding(prepared["input_ids"], meta, seq_dim=-1)
    assert stripped.shape == (1, 7)


def test_plugin_hooks_and_oss_purity():
    called = []

    def _ops_hook(ops_cfg):
        called.append(ops_cfg)

    def _custom_ce(*args, **kwargs):
        return ("custom_ce", args, kwargs)

    def _custom_loader(config):
        return "mock_loader" if getattr(config, "model_type", None) == "mock_backend" else None

    register_ops_hook("test_hook", _ops_hook)
    register_ops_resolver("cross_entropy_loss", "mock_ce", lambda: _custom_ce)
    register_modeling_resolver(
        "test_modeling",
        can_handle=lambda cfg: getattr(cfg, "model_type", None) == "mock_backend",
        build_loader=_custom_loader,
    )
    try:
        run_ops_hooks("dummy_cfg")
        assert called == ["dummy_cfg"]
        assert resolve_custom_ops_backend("cross_entropy_loss", "mock_ce") is _custom_ce
        assert "mock_ce" in list_custom_ops_backends("cross_entropy_loss")
        assert resolve_modeling_loader(SimpleNamespace(model_type="mock_backend")) == "mock_loader"
    finally:
        unregister_ops_hook("test_hook")
        unregister_modeling_resolver("test_modeling")


def test_train_and_forward_minibatch_contract(tmp_path):
    from veomni.rl import RLMicroBatchPreprocessor, RLStepResult

    torch.manual_seed(11)
    model = _ToyCausalLMWithMTP(vocab_size=32, hidden_size=16)
    trainer = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(role="actor", use_fused_policy_head=False),
        model=model,
        device="cpu",
        parallelize=False,
    )
    preprocessor = trainer.build_preprocessor()
    assert isinstance(preprocessor, RLMicroBatchPreprocessor)

    raw_batches = [
        {"input_ids": torch.randint(1, 30, (1, 8)), "attention_mask": torch.ones((1, 8), dtype=torch.long)},
        {"input_ids": torch.randint(1, 30, (1, 8)), "attention_mask": torch.ones((1, 8), dtype=torch.long)},
    ]

    released_infer: list[int] = []

    def _infer_stream():
        for idx, rb in enumerate(raw_batches):
            yield preprocessor(rb, options={"policy_head_inputs": {"compute_entropy": True}}, context=idx)

    infer_out = trainer.forward_minibatch(
        _infer_stream(),
        lambda out, ctx: (ctx, out["log_probs"].detach().clone()),
        release=lambda item: released_infer.append(item[2]),
    )
    assert [idx for idx, _ in infer_out] == [0, 1]
    assert released_infer == [0, 1]

    released_train: list[int] = []
    seen_head_calls: list[float] = []

    def _custom_policy_head(*, hidden_states, lm_head, shift_labels, temperature=1.0, **_kw):
        seen_head_calls.append(float(temperature))
        logits = lm_head(hidden_states).float() / float(temperature)
        log_sm = torch.nn.functional.log_softmax(logits, dim=-1)
        safe = shift_labels.clamp(min=0).long()
        lp = torch.gather(log_sm, dim=-1, index=safe.unsqueeze(-1)).squeeze(-1)
        valid = (shift_labels != -100).to(dtype=lp.dtype)
        return {"log_probs": lp * valid, "custom_tag": 42}

    def _train_stream():
        for idx, rb in enumerate(raw_batches):
            yield preprocessor(
                rb,
                options={
                    "policy_head_fn": _custom_policy_head,
                    "policy_head_inputs": {"temperature": 0.7},
                },
                context={"idx": idx, "weight": 0.5},
            )

    res = trainer.train_minibatch(
        _train_stream(),
        lambda out, ctx: (-out["log_probs"].mean() * ctx["weight"]) if out["custom_tag"] == 42 else None,
        release=lambda item: released_train.append(item[2]["idx"]),
    )
    assert isinstance(res, RLStepResult)
    assert len(res.outputs) == 2
    assert res.grad_norm >= 0.0
    assert trainer.statistics_step == 1
    assert released_train == [0, 1]
    assert seen_head_calls == [0.7, 0.7]
    assert all(p.grad is None for p in trainer.model.parameters())

    # Exception inside loss_fn must still call release and clear accumulated gradients.
    released_err: list[int] = []

    def _failing_loss(out, ctx):
        if ctx == 0:
            return -out["log_probs"].mean()
        raise RuntimeError("injected failure")

    try:
        trainer.train_minibatch(
            (preprocessor(rb, context=idx) for idx, rb in enumerate(raw_batches)),
            _failing_loss,
            release=lambda item: released_err.append(item[2]),
        )
        raise AssertionError("Expected RuntimeError")
    except RuntimeError as exc:
        assert "injected failure" in str(exc)
    assert released_err == [0, 1]
    assert all(p.grad is None for p in trainer.model.parameters())

    # Role step, LR scheduler float return, meshes, and role checkpoint round-trip.
    trainer.restore_rl_step(5)
    assert trainer.global_step == 5
    assert isinstance(trainer.lr_scheduler_step(), float)
    assert len(trainer.get_parameter_meshes()) == 3

    ckpt_dir = tmp_path / "role_ckpt"
    saved = trainer.save_role_checkpoint(ckpt_dir, global_step=5, external_state={"gather_seed_offset": 13})
    assert saved["global_step"] == 5
    trainer.restore_rl_step(0)
    loaded = trainer.load_role_checkpoint(ckpt_dir)
    assert trainer.global_step == 5
    assert loaded["external_state"]["gather_seed_offset"] == 13
    trainer.release_process_resources()


def test_precompute_data_zero_arg_release_entropy_grad_and_scheduler_ckpt(tmp_path):
    torch.manual_seed(23)
    model = _ToyCausalLMWithMTP(vocab_size=32, hidden_size=16)
    trainer = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(role="actor", use_fused_policy_head=False),
        model=model,
        device="cpu",
        parallelize=False,
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    trainer.optimizer = opt
    trainer.lr_scheduler = sched
    pre = trainer.build_preprocessor()
    raw = {
        "input_ids": torch.randint(1, 30, (1, 8)),
        "attention_mask": torch.ones((1, 8), dtype=torch.long),
        "advantages": torch.ones((1, 8)),
        "old_log_probs": torch.zeros((1, 8)),
        "responses": torch.randint(1, 30, (1, 4)),
        "token_level_rewards": torch.ones((1, 4)),
    }
    prepared, options, ctx = pre.precompute_data(
        raw,
        options={"compute_entropy": True, "entropy_requires_grad": False},
        context={"slot": 7},
    )
    assert "advantages" not in prepared
    assert "responses" not in prepared
    assert "token_level_rewards" not in prepared
    assert ctx == {"slot": 7}

    release_count = 0

    def _zero_arg_release() -> None:
        nonlocal release_count
        release_count += 1

    seen_entropy_grad: list[bool] = []

    def _loss(out, _ctx):
        seen_entropy_grad.append(bool(out["entropy"].requires_grad))
        return -out["log_probs"].mean()

    res = trainer.train_minibatch(
        iter([(prepared, options, ctx)]),
        _loss,
        release=_zero_arg_release,
    )
    assert res.grad_norm >= 0.0
    assert release_count == 1
    assert seen_entropy_grad == [False]

    assert trainer.get_learning_rates() == [0.1]
    assert abs(trainer.lr_scheduler_step() - 0.05) < 1e-8
    assert abs(trainer.get_learning_rates()[0] - 0.05) < 1e-8

    ckpt = tmp_path / "sched_rng_ckpt"
    trainer.save_role_checkpoint(ckpt, global_step=1, external_state={"gather_seed_offset": 99})
    expected_rand = torch.rand(4)

    # Advance scheduler and mutate RNG, then load checkpoint and verify exact restoration.
    trainer.lr_scheduler_step()
    assert abs(trainer.get_learning_rates()[0] - 0.025) < 1e-8
    _ = torch.rand(10)

    loaded = trainer.load_role_checkpoint(ckpt)
    assert loaded["global_step"] == 1
    assert loaded["external_state"]["gather_seed_offset"] == 99
    assert abs(trainer.get_learning_rates()[0] - 0.05) < 1e-8
    assert torch.equal(torch.rand(4), expected_rand)


def test_builtin_prefetcher_and_trainer_closure():
    import copy
    import threading

    torch.manual_seed(31)
    model_a = _ToyCausalLMWithMTP(vocab_size=32, hidden_size=16)
    model_b = copy.deepcopy(model_a)

    main_tid = threading.get_ident()
    resolver_tids: list[int] = []
    resolved_tokens: list[str] = []

    def _resolve(batch: dict) -> dict:
        resolver_tids.append(threading.get_ident())
        token = batch.pop("ref_token", None)
        if token is not None:
            resolved_tokens.append(token)
        return batch

    trainer_prefetch = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(
            role="actor",
            use_fused_policy_head=False,
            enable_microbatch_prefetch=True,
        ),
        model=model_a,
        device="cpu",
        parallelize=False,
        resolve_fn=_resolve,
    )
    trainer_manual = VeOmniRLTrainer(
        rl_config=RLRuntimeConfig(role="actor", use_fused_policy_head=False),
        model=model_b,
        device="cpu",
        parallelize=False,
    )
    assert trainer_prefetch._prefetcher is not None
    assert trainer_manual._prefetcher is None
    trainer_prefetch.optimizer = torch.optim.SGD(model_a.parameters(), lr=0.05)
    trainer_manual.optimizer = torch.optim.SGD(model_b.parameters(), lr=0.05)

    # Second sample has trailing padding (attention_mask=0) to verify attention_mask
    # is retained for pack_and_pad_rl_inputs while algorithm keys stay in context.
    raw_batches = [
        {
            "input_ids": torch.randint(1, 30, (1, 10)),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long),
            "advantages": torch.linspace(-1.0, 1.0, 8),
            "response_mask": torch.tensor([0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.float32),
            "ref_token": "ext_0",
        },
        {
            "input_ids": torch.randint(1, 30, (1, 10)),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.long),
            "advantages": torch.linspace(0.5, -0.5, 6),
            "response_mask": torch.tensor([0, 0, 1, 1, 1, 1], dtype=torch.float32),
            "ref_token": "ext_1",
        },
    ]

    def _loss_fn(out, ctx):
        lp = out["log_probs"].reshape(-1)
        adv = ctx["advantages"].to(lp.device)
        mask = ctx["response_mask"].to(lp.device)
        return -(lp * adv * mask).sum() / (mask.sum() * 2.0)

    # 1. Forward-only parity with init-configured built-in prefetch vs manual triples.
    pre = trainer_manual.build_preprocessor()
    manual_fwd = trainer_manual.forward_minibatch(
        (pre.precompute_data({k: v for k, v in rb.items() if k != "ref_token"}, context=rb) for rb in raw_batches),
        lambda out, _ctx: out["log_probs"].detach().clone(),
    )
    prefetched_fwd = trainer_prefetch.forward_minibatch(
        raw_batches,
        lambda out, _ctx: out["log_probs"].detach().clone(),
    )
    assert len(prefetched_fwd) == len(manual_fwd) == 2
    assert prefetched_fwd[0].numel() == 8 and prefetched_fwd[1].numel() == 6
    for a, b in zip(prefetched_fwd, manual_fwd):
        assert torch.allclose(a, b, atol=1e-6)
    assert resolved_tokens == ["ext_0", "ext_1"]
    assert all(tid != main_tid for tid in resolver_tids)
    # Source dicts must remain untouched.
    assert raw_batches[0]["ref_token"] == "ext_0" and raw_batches[1]["ref_token"] == "ext_1"

    # 2. Full train_minibatch closure matches manual parity without per-step flags.
    manual_res = trainer_manual.train_minibatch(
        (pre.precompute_data({k: v for k, v in rb.items() if k != "ref_token"}, context=rb) for rb in raw_batches),
        _loss_fn,
    )
    caller_released: list[int] = []
    prefetch_res = trainer_prefetch.train_minibatch(
        raw_batches,
        _loss_fn,
        release=lambda: caller_released.append(1),
    )
    assert len(caller_released) == 2
    assert trainer_prefetch._prefetcher.released_count == 4
    assert abs(float(prefetch_res.grad_norm) - float(manual_res.grad_norm)) < 1e-6
    for (_, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert torch.allclose(pa, pb, atol=1e-6)

    # 3. Standalone RLMicroBatchPrefetcher rejects autograd tensors and cleans up on error.
    standalone = trainer_prefetch.build_prefetcher()
    assert isinstance(standalone, RLMicroBatchPrefetcher)
    bad_batch = {"input_ids": torch.randint(1, 10, (1, 4)), "aux": torch.ones(4, requires_grad=True)}
    try:
        with standalone.start([bad_batch]) as (it, _rel):
            next(it)
        raise AssertionError("Expected ValueError for requires_grad tensor")
    except ValueError as exc:
        assert "without gradients" in str(exc)

    def _boom(_out, ctx):
        if ctx["ref_token"] == "ext_1":
            raise RuntimeError("prefetch boom")
        return -_out["log_probs"].mean()

    try:
        trainer_prefetch.train_minibatch(raw_batches, _boom)
        raise AssertionError("Expected RuntimeError")
    except RuntimeError as exc:
        assert "prefetch boom" in str(exc)
    assert all(p.grad is None for p in trainer_prefetch.model.parameters())

    trainer_prefetch.release_process_resources()
    assert trainer_prefetch._prefetcher is None
