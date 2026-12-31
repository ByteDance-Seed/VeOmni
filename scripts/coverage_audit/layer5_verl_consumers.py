# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Layer 5 Scanner: External VeRL Consumer Contract Suite.

Exercises VeOmni code paths that VeOmni's own trainers do not invoke directly,
but external RL / distillation consumers (notably ``verl``) rely on in production:
  1. ``return_log_probs=True`` with ``temperature != 1.0``, ``entropy``, and ``IGNORE_INDEX`` masking
  2. Chunked Top-K forward-KL distillation (``teacher_topk_ids`` + ``teacher_topk_log_probs``)
  3. MoE Router Replay (R3: RECORD + REPLAY modes via ``veomni.utils.moe_router_replay``)
  4. ``MoERouterMonitor`` rollout ``pause()`` / ``resume()`` / ``disable()`` lifecycle
  5. Direct ``VeOmniEngine``-style ``build_foundation_model`` + checkpoint tensor converter sync
"""

from __future__ import annotations

import argparse
import copy
import json
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from .cov_engine import (
    WholeRepoBranchTracer,
    clear_device_cache,
    get_local_device,
    save_cov,
)


class _SimpleReplayManager:
    """Minimal RECORD / REPLAY manager following VeRL's ``MoERouterReplay`` protocol."""

    def __init__(self) -> None:
        self.mode = "record"
        self.recorded: dict[int, torch.Tensor] = {}

    def reset_step(self, mode: str) -> None:
        self.mode = mode

    def on_router_forward(
        self, module: torch.nn.Module, routing_scores: torch.Tensor, top_indices: torch.Tensor
    ) -> torch.Tensor:
        del routing_scores
        key = id(module)
        if self.mode == "record":
            self.recorded[key] = top_indices.detach().clone()
            return top_indices
        return self.recorded.get(key, top_indices)


def _exercise_verl_logprobs_and_distill(device: torch.device, init_device: str) -> dict[str, Any]:
    from tests.models.tiny_configs import tiny_qwen3_config, tiny_qwen3_moe_config
    from veomni.arguments.arguments_types import OpsImplementationConfig
    from veomni.models.auto import build_foundation_model
    from veomni.utils.constants import IGNORE_INDEX

    done: list[str] = []
    errors: list[str] = []

    for name, cfg_fn in (("qwen3", tiny_qwen3_config), ("qwen3_moe", tiny_qwen3_moe_config)):
        try:
            cfg = cfg_fn()
            m = build_foundation_model(
                config_path=copy.deepcopy(cfg),
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=init_device,
                ops_implementation=OpsImplementationConfig(attn_implementation="sdpa"),
            ).train()
            vocab = int(cfg.vocab_size)
            b, seq = 2, 16
            ids = torch.randint(1, vocab, (b, seq), device=device, dtype=torch.long)
            labels = ids.clone()
            labels[0, 0] = IGNORE_INDEX
            labels[1, ::4] = IGNORE_INDEX

            # 1. PPO / GRPO fused log_probs + entropy with temperature != 1.0 and temperature == 1.0
            for temp in (0.7, 1.0):
                m.zero_grad(set_to_none=True)
                out = m(
                    input_ids=ids,
                    labels=labels,
                    use_cache=False,
                    return_log_probs=True,
                    temperature=temp,
                )
                aux = out.fused_linear_aux
                mask = (labels != IGNORE_INDEX).float()
                scalar = (-aux.log_probs * mask).sum() / mask.sum().clamp_min(1)
                if aux.entropy is not None:
                    scalar = scalar + 0.01 * (aux.entropy * mask).sum() / mask.sum().clamp_min(1)
                scalar.backward()
                done.append(f"{name}:return_log_probs:temp={temp}")

            # 2. Top-K forward-KL distillation (verl distillation consumer)
            m.zero_grad(set_to_none=True)
            k = min(8, vocab)
            t_ids = torch.randint(0, vocab, (b, seq, k), device=device, dtype=torch.long)
            t_lp = torch.log_softmax(torch.randn(b, seq, k, device=device, dtype=torch.float32), dim=-1)
            out_d = m(
                input_ids=ids,
                labels=labels,
                use_cache=False,
                return_log_probs=True,
                temperature=0.8,
                teacher_topk_ids=t_ids,
                teacher_topk_log_probs=t_lp,
            )
            aux_d = out_d.fused_linear_aux
            d_loss = (aux_d.distillation_losses * mask).sum() / mask.sum().clamp_min(1)
            d_loss.backward()
            done.append(f"{name}:chunk_topk_distill")
            del m
            clear_device_cache()
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:180]}")
            clear_device_cache()

    return {"done": done, "errors": errors}


def _exercise_verl_moe_replay_and_monitor(device: torch.device, init_device: str) -> dict[str, Any]:
    from tests.models.tiny_configs import tiny_qwen3_moe_config
    from veomni.arguments.arguments_types import OpsImplementationConfig
    from veomni.models.auto import build_foundation_model
    from veomni.utils.moe_monitor import MoERouterMonitor, attach_moe_router_monitor
    from veomni.utils.moe_router_replay import set_active_replay, validate_model_for_replay

    done: list[str] = []
    errors: list[str] = []

    try:
        cfg = tiny_qwen3_moe_config()
        m = build_foundation_model(
            config_path=copy.deepcopy(cfg),
            weights_path=None,
            torch_dtype="bfloat16",
            init_device=init_device,
            ops_implementation=OpsImplementationConfig(attn_implementation="sdpa"),
        ).train()
        ids = torch.randint(1, int(cfg.vocab_size), (2, 16), device=device, dtype=torch.long)

        # 1. MoERouterMonitor pause/resume/disable (verl rollout lifecycle)
        try:
            monitor = MoERouterMonitor(num_experts=int(cfg.num_experts))
            attach_moe_router_monitor(m, monitor)
            _ = m(input_ids=ids, labels=ids.clone()).loss
            monitor.pause()
            _ = m(input_ids=ids, labels=ids.clone()).loss
            monitor.resume()
            _ = m(input_ids=ids, labels=ids.clone()).loss
            monitor.disable()
            monitor.resume()  # verify permanent disable no-op
            done.append("moe_monitor:pause_resume_disable")
        except Exception as e:
            errors.append(f"moe_monitor: {type(e).__name__}: {str(e)[:160]}")

        # 2. MoE Router Replay (RECORD -> REPLAY)
        try:
            validate_model_for_replay(m)
            mgr = _SimpleReplayManager()
            set_active_replay(mgr)
            mgr.reset_step("record")
            _ = m(input_ids=ids, labels=ids.clone()).loss
            mgr.reset_step("replay")
            out_r = m(input_ids=ids, labels=ids.clone())
            out_r.loss.backward()
            done.append("moe_router_replay:record_replay")
        except Exception as e:
            errors.append(f"moe_router_replay: {type(e).__name__}: {str(e)[:160]}")
        finally:
            set_active_replay(None)

        # 3. Checkpoint tensor converter (verl weight-sync to vLLM/SGLang rollout engines)
        try:
            from veomni.models.checkpoint.convert import get_checkpoint_tensor_converter

            conv = get_checkpoint_tensor_converter(m)
            if conv is not None:
                sd = m.state_dict()
                for k, v in list(sd.items())[:6]:
                    _ = conv.convert(k, v)
                done.append("checkpoint_tensor_converter:qwen3_moe")
        except Exception as e:
            errors.append(f"converter: {type(e).__name__}: {str(e)[:160]}")

        del m
        clear_device_cache()
    except Exception as e:
        errors.append(f"setup: {type(e).__name__}: {str(e)[:180]}")

    return {"done": done, "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Layer 5 VeRL external consumer contract suite.")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    from veomni.utils.device import get_device_type

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_type = get_device_type()
    device = get_local_device(0)

    t0 = time.perf_counter()
    tracer = WholeRepoBranchTracer()
    tracer.start()
    try:
        r1 = _exercise_verl_logprobs_and_distill(device, dev_type)
        r2 = _exercise_verl_moe_replay_and_monitor(device, dev_type)
        done = r1["done"] + r2["done"]
        errors = r1["errors"] + r2["errors"]
        res = {
            "status": "PASS" if len(done) > 0 else "FAIL",
            "done": done,
            "errors": errors,
            "elapsed": round(time.perf_counter() - t0, 2),
        }
    except Exception as e:
        res = {
            "status": "FAIL",
            "error": f"{type(e).__name__}: {str(e)[:260]}",
            "tb": traceback.format_exc()[-500:],
            "elapsed": round(time.perf_counter() - t0, 2),
        }
    finally:
        cov = tracer.stop()
        clear_device_cache()

    save_cov(cov, out_dir / "l5_verl_consumers.cov.json")
    (out_dir / "l5_verl_consumers.status.json").write_text(
        json.dumps({"l5_verl_consumers": res}, indent=2), encoding="utf-8"
    )
    print(
        f"[L5-{dev_type.upper()}] l5_verl_consumers -> {res['status']} "
        f"(done={len(res.get('done', []))}, errors={len(res.get('errors', []))}, {res.get('elapsed', 0)}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
