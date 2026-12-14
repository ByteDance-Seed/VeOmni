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

"""Standalone 3-Step Golden RL Alignment Runner and Parity Comparator.

Captures and compares per-step RL quantities across engines:
- ``log_probs`` (per-token)
- ``entropy`` (per-token)
- ``policy_loss`` (scalar)
- ``grad_norm`` (global L2 norm)
- ``param_update_norm`` (L2 norm of ``w_{t+1} - w_t``)
- ``expert_mismatch`` (MoE router replay mismatch rate, must be 0.0 under replay)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn


@dataclass
class GoldenStepRecord:
    """Captured numerical outputs from a single RL Golden step."""

    step: int
    log_probs: torch.Tensor
    entropy: torch.Tensor
    policy_loss: float
    grad_norm: float
    param_update_norm: float
    expert_mismatch: float = 0.0
    extra_metrics: dict[str, float] = field(default_factory=dict)

    def to_cpu_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "log_probs": self.log_probs.detach().float().cpu(),
            "entropy": self.entropy.detach().float().cpu(),
            "policy_loss": float(self.policy_loss),
            "grad_norm": float(self.grad_norm),
            "param_update_norm": float(self.param_update_norm),
            "expert_mismatch": float(self.expert_mismatch),
            "extra_metrics": dict(self.extra_metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldenStepRecord:
        return cls(
            step=int(data["step"]),
            log_probs=data["log_probs"],
            entropy=data["entropy"],
            policy_loss=float(data["policy_loss"]),
            grad_norm=float(data["grad_norm"]),
            param_update_norm=float(data["param_update_norm"]),
            expert_mismatch=float(data.get("expert_mismatch", 0.0)),
            extra_metrics=dict(data.get("extra_metrics") or {}),
        )


def grpo_clipped_policy_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    clip_ratio: float = 0.2,
    ref_log_probs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> torch.Tensor:
    """Standard deterministic GRPO clipped surrogate policy loss for Golden alignment."""
    mask = response_mask.to(dtype=log_probs.dtype)
    ratio = torch.exp(log_probs - old_log_probs)
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
    pg_loss = torch.maximum(pg_loss1, pg_loss2)
    if ref_log_probs is not None and kl_coef > 0.0:
        # k3 KL estimator: exp(ref - curr) - (ref - curr) - 1
        diff = ref_log_probs - log_probs
        kl = torch.exp(diff) - diff - 1.0
        pg_loss = pg_loss + kl_coef * kl
    denom = mask.sum().clamp_min(1.0)
    return (pg_loss * mask).sum() / denom


def snapshot_parameters(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot local trainable parameters on CPU for update-norm tracking."""
    snap: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            t = param.detach()
            if hasattr(t, "to_local"):
                t = t.to_local()
            snap[name] = t.cpu().clone()
    return snap


def compute_param_update_norm(model: nn.Module, before: dict[str, torch.Tensor]) -> float:
    """Compute global L2 norm of ``param_after - param_before`` across trainable params."""
    sq_sum = 0.0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in before:
                continue
            t = param.detach()
            if hasattr(t, "to_local"):
                t = t.to_local()
            diff = t.float().cpu() - before[name].float()
            sq_sum += float(diff.pow(2).sum().item())
    if torch.distributed.is_initialized():
        reduce_device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() and torch.distributed.get_backend() == "nccl"
            else next(model.parameters()).device
        )
        buf = torch.tensor([sq_sum], dtype=torch.float64, device=reduce_device)
        torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM)
        sq_sum = float(buf.item())
    return sq_sum**0.5


def run_golden_steps(
    trainer: Any,
    golden_batches: Sequence[dict[str, Any]],
    *,
    loss_fn: Callable[[dict[str, Any], dict[str, Any]], torch.Tensor] | None = None,
    num_steps: int = 3,
    clip_grad_norm: float = 1.0,
) -> list[GoldenStepRecord]:
    """Execute ``num_steps`` deterministic RL update steps on ``trainer`` and capture Golden records."""
    records: list[GoldenStepRecord] = []
    steps_to_run = min(num_steps, len(golden_batches))

    def _default_loss(outputs: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
        lp = outputs["log_probs"]
        old_lp = batch.get("old_log_probs")
        if old_lp is None:
            old_lp = lp.detach()
        else:
            old_lp = old_lp.to(device=lp.device, dtype=lp.dtype)
        adv = batch.get("advantages")
        if adv is None:
            adv = torch.ones_like(lp)
        else:
            adv = adv.to(device=lp.device, dtype=lp.dtype)
        mask = batch.get("response_mask")
        if mask is None:
            mask = torch.ones_like(lp)
        else:
            mask = mask.to(device=lp.device, dtype=lp.dtype)
        ref_lp = batch.get("ref_log_probs")
        if ref_lp is not None:
            ref_lp = ref_lp.to(device=lp.device, dtype=lp.dtype)
        return grpo_clipped_policy_loss(
            lp,
            old_lp,
            adv,
            mask,
            clip_ratio=float(batch.get("clip_ratio", 0.2)),
            ref_log_probs=ref_lp,
            kl_coef=float(batch.get("kl_coef", 0.0)),
        )

    effective_loss_fn = loss_fn or _default_loss

    for step in range(steps_to_run):
        batch = golden_batches[step]
        opt_tracks_norm = bool(getattr(getattr(trainer, "optimizer", None), "tracks_update_sq_norm", False))
        before = None if opt_tracks_norm else snapshot_parameters(trainer.model)

        captured: list[dict[str, Any]] = []

        def _capture_and_loss(
            outputs: dict[str, Any],
            ctx: dict[str, Any],
            _captured: list[dict[str, Any]] = captured,
        ) -> torch.Tensor:
            _captured.append(
                {
                    "log_probs": outputs["log_probs"].detach().float().cpu(),
                    "entropy": outputs.get("entropy", torch.zeros_like(outputs["log_probs"])).detach().float().cpu(),
                }
            )
            return effective_loss_fn(outputs, ctx)

        with trainer.train_mode():
            step_result = trainer.train_minibatch(
                iter([(batch, {}, batch)]),
                _capture_and_loss,
                max_grad_norm=clip_grad_norm,
            )
            if getattr(trainer, "lr_scheduler", None) is not None:
                trainer.lr_scheduler_step()

        if opt_tracks_norm:
            sq_sum = float(getattr(trainer.optimizer, "_last_step_update_sq_norm", 0.0))
            if torch.distributed.is_initialized():
                reduce_device = (
                    torch.device("cuda", torch.cuda.current_device())
                    if torch.cuda.is_available() and torch.distributed.get_backend() == "nccl"
                    else next(trainer.model.parameters()).device
                )
                buf = torch.tensor([sq_sum], dtype=torch.float64, device=reduce_device)
                torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM)
                sq_sum = float(buf.item())
            update_norm = sq_sum**0.5
        else:
            assert before is not None
            update_norm = compute_param_update_norm(trainer.model, before)
        mb_out = captured[0]
        loss_val = float(step_result.outputs[0].item())
        grad_norm_val = float(step_result.grad_norm or 0.0)
        res_metrics = dict(step_result.metrics or {})
        records.append(
            GoldenStepRecord(
                step=step,
                log_probs=mb_out["log_probs"],
                entropy=mb_out["entropy"],
                policy_loss=loss_val,
                grad_norm=grad_norm_val,
                param_update_norm=float(update_norm),
                expert_mismatch=float(res_metrics.get("expert_mismatch_mean", 0.0)),
                extra_metrics={k: float(v) for k, v in res_metrics.items() if isinstance(v, (int, float))},
            )
        )
        captured.clear()
        del mb_out, step_result
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(
                f"[Golden] step={step} loss={loss_val:.6e} "
                f"grad_norm={grad_norm_val:.6e} "
                f"update_norm={float(update_norm):.6e}",
                flush=True,
            )

    return records


@dataclass
class GoldenParityReport:
    """Comparison summary between reference and candidate Golden runs."""

    passed: bool
    mode: str
    per_step: list[dict[str, float]]
    max_log_prob_abs_err: float
    max_log_prob_rel_err: float
    max_entropy_rel_err: float
    max_loss_rel_err: float
    max_grad_norm_rel_err: float
    max_update_norm_rel_err: float
    max_expert_mismatch: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rel_err(a: float, b: float, eps: float = 1e-8) -> float:
    return abs(a - b) / max(abs(a), abs(b), eps)


def compare_golden_parity(
    reference: Sequence[GoldenStepRecord],
    candidate: Sequence[GoldenStepRecord],
    *,
    mode: str = "prod",
    log_prob_rel_tol: float | None = None,
    scalar_rel_tol: float | None = None,
    atol: float | None = None,
) -> GoldenParityReport:
    """Compare two 3-Step Golden runs under ``'bitwise'`` or ``'prod'`` thresholds."""
    if len(reference) != len(candidate):
        raise ValueError(f"Golden step count mismatch: {len(reference)} vs {len(candidate)}")

    if mode == "bitwise":
        eff_atol = 0.0 if atol is None else atol
        eff_lp_rel = 0.0 if log_prob_rel_tol is None else log_prob_rel_tol
        eff_sc_rel = 0.0 if scalar_rel_tol is None else scalar_rel_tol
    else:
        eff_atol = 1e-2 if atol is None else atol
        eff_lp_rel = 1e-3 if log_prob_rel_tol is None else log_prob_rel_tol
        eff_sc_rel = 1e-3 if scalar_rel_tol is None else scalar_rel_tol

    per_step: list[dict[str, float]] = []
    max_lp_abs = 0.0
    max_lp_rel = 0.0
    max_ent_rel = 0.0
    max_loss_rel = 0.0
    max_gn_rel = 0.0
    max_un_rel = 0.0
    max_mm = 0.0
    all_ok = True

    for ref_s, cand_s in zip(reference, candidate):
        ref_lp = ref_s.log_probs.float().reshape(-1)
        cand_lp = cand_s.log_probs.float().reshape(-1)
        lp_diff = (ref_lp - cand_lp).abs()
        lp_abs = float(lp_diff.max().item()) if lp_diff.numel() else 0.0
        lp_denom = torch.maximum(ref_lp.abs(), cand_lp.abs()).clamp_min(1e-6)
        lp_rel = float((lp_diff / lp_denom).mean().item()) if lp_diff.numel() else 0.0

        ref_ent = ref_s.entropy.float().reshape(-1)
        cand_ent = cand_s.entropy.float().reshape(-1)
        ent_diff = (ref_ent - cand_ent).abs()
        ent_denom = torch.maximum(ref_ent.abs(), cand_ent.abs()).clamp_min(1e-6)
        ent_rel = float((ent_diff / ent_denom).mean().item()) if ent_diff.numel() else 0.0

        loss_rel = _rel_err(ref_s.policy_loss, cand_s.policy_loss)
        gn_rel = _rel_err(ref_s.grad_norm, cand_s.grad_norm)
        un_rel = _rel_err(ref_s.param_update_norm, cand_s.param_update_norm)
        mm = max(ref_s.expert_mismatch, cand_s.expert_mismatch)

        if mode == "bitwise":
            step_ok = lp_abs <= eff_atol and ent_diff.max().item() <= eff_atol and loss_rel <= eff_sc_rel and mm == 0.0
        else:
            step_ok = (
                (lp_rel <= eff_lp_rel or lp_abs <= eff_atol)
                and ent_rel <= max(eff_lp_rel * 5.0, 5e-3)
                and loss_rel <= eff_sc_rel
                and gn_rel <= max(eff_sc_rel * 10.0, 1e-2)
                and un_rel <= max(eff_sc_rel * 10.0, 1e-2)
                and mm == 0.0
            )

        all_ok = all_ok and step_ok
        max_lp_abs = max(max_lp_abs, lp_abs)
        max_lp_rel = max(max_lp_rel, lp_rel)
        max_ent_rel = max(max_ent_rel, ent_rel)
        max_loss_rel = max(max_loss_rel, loss_rel)
        max_gn_rel = max(max_gn_rel, gn_rel)
        max_un_rel = max(max_un_rel, un_rel)
        max_mm = max(max_mm, mm)

        per_step.append(
            {
                "step": float(ref_s.step),
                "log_prob_max_abs_err": lp_abs,
                "log_prob_mean_rel_err": lp_rel,
                "entropy_mean_rel_err": ent_rel,
                "policy_loss_rel_err": loss_rel,
                "grad_norm_rel_err": gn_rel,
                "param_update_norm_rel_err": un_rel,
                "expert_mismatch": mm,
                "passed": float(1.0 if step_ok else 0.0),
            }
        )

    return GoldenParityReport(
        passed=all_ok,
        mode=mode,
        per_step=per_step,
        max_log_prob_abs_err=max_lp_abs,
        max_log_prob_rel_err=max_lp_rel,
        max_entropy_rel_err=max_ent_rel,
        max_loss_rel_err=max_loss_rel,
        max_grad_norm_rel_err=max_gn_rel,
        max_update_norm_rel_err=max_un_rel,
        max_expert_mismatch=max_mm,
    )


def save_golden_artifacts(
    output_dir: str | Path,
    *,
    golden_inputs: Sequence[dict[str, Any]] | None = None,
    records: Sequence[GoldenStepRecord] | None = None,
    report: GoldenParityReport | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Save ``rl_golden_inputs.pt`` and ``rl_golden_parity.pt`` artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    if golden_inputs is not None:
        cpu_inputs = []
        for batch in golden_inputs:
            cpu_inputs.append({k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()})
        p = out / "rl_golden_inputs.pt"
        torch.save({"batches": cpu_inputs, "metadata": metadata or {}}, p)
        paths["inputs"] = str(p)

    if records is not None or report is not None:
        payload: dict[str, Any] = {"metadata": metadata or {}}
        if records is not None:
            payload["steps"] = [r.to_cpu_dict() for r in records]
        if report is not None:
            payload["report"] = report.to_dict()
        p = out / "rl_golden_parity.pt"
        torch.save(payload, p)
        paths["parity"] = str(p)

    return paths


def load_golden_artifacts(path: str | Path) -> dict[str, Any]:
    """Load saved ``rl_golden_inputs.pt`` or ``rl_golden_parity.pt`` artifact."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    if "steps" in data:
        data["records"] = [GoldenStepRecord.from_dict(s) for s in data["steps"]]
    return data
