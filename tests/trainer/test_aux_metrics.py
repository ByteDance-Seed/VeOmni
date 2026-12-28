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

"""Tests for ``outputs.aux_metrics`` on the trainer's reporting path.

``loss_dict`` carries a reduction contract a diagnostic does not share: every
entry is pre-weighted by its share of the step's tokens, so ``postforward``
summing it yields the backward scalar and ``train_step`` summing it across micro
batches yields the step's mean loss. Both summations are wrong for a metric — the
first would fold it into the objective, the second would report it
``gradient_accumulation_steps`` times too large — so metrics travel in their own
dict and are averaged instead. These tests pin that separation end to end, the
averaging, and the route to the ``training/<key>`` name that reaches wandb.
"""

import os
import time
from contextlib import nullcontext
from types import SimpleNamespace


os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import pytest
import torch

import veomni.trainer.base as base_trainer_module
import veomni.trainer.callbacks.trace_callback as trace_callback_module
import veomni.trainer.text_trainer as text_trainer_module
import veomni.trainer.vlm_trainer as vlm_trainer_module
from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments.arguments_types import OffloadConfig
from veomni.trainer.base import BaseTrainer
from veomni.trainer.callbacks.base import TrainerState
from veomni.trainer.callbacks.trace_callback import RESERVED_TRAINING_METRIC_NAMES
from veomni.trainer.text_trainer import TextTrainer
from veomni.trainer.vlm_trainer import VLMTrainer


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _Output:
    """A model output that carries aux metrics, as DeepSeek-V4's does."""

    def __init__(self, loss, aux_metrics):
        self.loss = loss
        self.aux_metrics = aux_metrics


class _PlainOutput:
    """A model output with no ``aux_metrics`` attribute — every other model."""

    def __init__(self, loss):
        self.loss = loss


@pytest.fixture
def identity_loss(monkeypatch):
    """Neutralize ``mean_global_loss``: it all-reduces, so it needs a process group.

    The token weighting it applies is not under test here; what is under test is
    what ``postforward`` does with the dict it returns.
    """
    monkeypatch.setattr(
        base_trainer_module,
        "mean_global_loss",
        lambda losses, *token_len_args: {"foundation_loss": losses},
    )


def _bare_trainer() -> BaseTrainer:
    trainer = object.__new__(BaseTrainer)
    trainer.micro_batch_token_len = {}
    trainer.micro_batches_token_len = {}
    return trainer


def test_aux_metrics_are_kept_out_of_the_losses(identity_loss):
    """The metric is returned separately, so no summation of losses can reach it.

    ``postforward`` sums ``loss_dict`` for the backward scalar, and it is not the
    only consumer to do so, so the guarantee has to be structural rather than an
    ordering invariant. 1000.0 against a loss of 2.0 makes a leak unmistakable.
    """
    trainer = _bare_trainer()
    lm_loss = torch.tensor(2.0, requires_grad=True)
    outputs = _Output(lm_loss, {"indexer_kl": torch.tensor(1000.0)})

    loss, loss_dict, aux_metrics = BaseTrainer.postforward(trainer, outputs, {})

    assert loss.item() == pytest.approx(2.0), "aux metrics must not enter the backward scalar"
    assert aux_metrics["indexer_kl"].item() == pytest.approx(1000.0)
    assert list(loss_dict) == ["foundation_loss"], "a metric in loss_dict would be summed as a loss"
    # The invariant that makes the separation worth having: anything that sums the
    # losses -- here or in a future caller -- cannot pick up a diagnostic.
    assert torch.stack(list(loss_dict.values())).sum().item() == pytest.approx(2.0)


def test_reported_aux_metric_carries_no_gradient(identity_loss):
    """A metric that still had a graph must be detached on the way out.

    ``train_step`` only ever calls ``.item()`` on it, but an attached tensor
    parked in a dict keeps its whole graph alive for the step.
    """
    trainer = _bare_trainer()
    attached = (torch.tensor(3.0, requires_grad=True) * 2).sum()
    assert attached.requires_grad, "the fixture tensor must start out attached"
    outputs = _Output(torch.tensor(2.0, requires_grad=True), {"indexer_kl": attached})

    _, _, aux_metrics = BaseTrainer.postforward(trainer, outputs, {})

    assert not aux_metrics["indexer_kl"].requires_grad
    assert aux_metrics["indexer_kl"].grad_fn is None


def test_output_without_aux_metrics_attribute_is_unchanged(identity_loss):
    """The common case: ``postforward`` is shared by every model in the repo."""
    trainer = _bare_trainer()
    outputs = _PlainOutput(torch.tensor(2.0, requires_grad=True))

    loss, loss_dict, aux_metrics = BaseTrainer.postforward(trainer, outputs, {})

    assert loss.item() == pytest.approx(2.0)
    assert list(loss_dict) == ["foundation_loss"]
    assert aux_metrics == {}


@pytest.mark.parametrize("reported", [None, {}], ids=["none", "empty"])
def test_absent_aux_metrics_add_no_keys(identity_loss, reported):
    trainer = _bare_trainer()
    outputs = _Output(torch.tensor(2.0, requires_grad=True), reported)

    loss, loss_dict, aux_metrics = BaseTrainer.postforward(trainer, outputs, {})

    assert loss.item() == pytest.approx(2.0)
    assert list(loss_dict) == ["foundation_loss"]
    assert aux_metrics == {}


def test_aux_metric_colliding_with_a_loss_key_is_rejected(identity_loss):
    """Separate dicts do not separate the ``training/`` namespace they share.

    Nothing diverges — the metric never touches the objective — but
    ``EnvironMeterCallback`` publishes both dicts under the same prefix, so the
    auxiliary value would surface as ``training/foundation_loss``: a loss curve
    silently reading someone else's number.
    """
    trainer = _bare_trainer()
    outputs = _Output(torch.tensor(2.0, requires_grad=True), {"foundation_loss": torch.tensor(1000.0)})

    with pytest.raises(ValueError, match="already reported under"):
        BaseTrainer.postforward(trainer, outputs, {})


@pytest.mark.parametrize("reserved", sorted(RESERVED_TRAINING_METRIC_NAMES))
def test_aux_metric_colliding_with_a_callback_owned_name_is_rejected(identity_loss, reserved):
    """These clash one layer later than a loss key, in the published namespace.

    ``EnvironMeterCallback`` adds them to ``training/`` itself, so they are absent
    from ``loss_dict`` and the loss-key check alone would let them through.
    """
    trainer = _bare_trainer()
    outputs = _Output(torch.tensor(2.0, requires_grad=True), {reserved: torch.tensor(1000.0)})

    with pytest.raises(ValueError, match="already reported under"):
        BaseTrainer.postforward(trainer, outputs, {})


def _accumulating_trainer(outputs, recorded):
    """A ``BaseTrainer`` reduced to the parts ``train_step`` touches.

    Everything stubbed here is off the reporting path — process groups, the
    optimizer, grad clipping, the model. The accumulation loop itself, and the
    ``postforward`` it calls, are the real ones.
    """
    trainer = _bare_trainer()
    trainer.state = TrainerState(global_step=0)
    model_args = SimpleNamespace(
        optimizer=SimpleNamespace(max_grad_norm=1.0),
        accelerator=SimpleNamespace(
            dp_replicate_size=1,
            fsdp_config=SimpleNamespace(fsdp_mode="fsdp2", reshard_after_backward=True),
            offload_config=OffloadConfig(),
        ),
    )
    trainer.model = SimpleNamespace(
        clip_grad_norm=lambda: 0.0,
        optimizer=SimpleNamespace(step=lambda: None, zero_grad=lambda: None),
        lr_scheduler=SimpleNamespace(step=lambda: None),
        args=model_args,
    )
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(sync_each_train_step=False),
        model=model_args,
    )
    trainer._callbacks = []

    remaining = iter(outputs)
    # Stands in for the forward + backward, so the real postforward runs on a
    # real per-micro-batch model output without a model or autograd.
    trainer.forward_backward_step = lambda micro_batch: BaseTrainer.postforward(trainer, next(remaining), micro_batch)
    # ``TextTrainer`` / ``VLMTrainer`` route their ``on_step_end`` through the
    # base trainer, so patching it here captures the step totals for all three.
    trainer.on_step_end = lambda loss=None, loss_dict=None, grad_norm=None, aux_metrics=None: recorded.update(
        loss=loss, loss_dict=loss_dict, aux_metrics=aux_metrics
    )
    return trainer


# ``TextTrainer`` and ``VLMTrainer`` do not reuse ``BaseTrainer.train_step``; each
# keeps its own copy of the accumulation loop, and so has to reduce the metrics
# itself. Running every case through all three is what keeps them from drifting.
_TRAIN_STEP_OWNERS = {
    "base": (base_trainer_module, None),
    "text": (text_trainer_module, TextTrainer),
    "vlm": (vlm_trainer_module, VLMTrainer),
}


def _local_loss_token_reduce(token_len, *, error=None, **_kwargs):
    if error is not None:
        raise error
    return {key: value.item() for key, value in token_len.items()}


@pytest.fixture(params=sorted(_TRAIN_STEP_OWNERS))
def run_train_step(request, monkeypatch):
    """Runs one training step through whichever trainer owns the loop."""
    module, wrapper_cls = _TRAIN_STEP_OWNERS[request.param]
    monkeypatch.setattr(module, "synchronize", lambda: None)
    monkeypatch.setattr(module, "use_parallel_state", lambda name: nullcontext(), raising=False)

    # Single process: the all-reduce over the step's token denominators is the identity.
    def prepare_counts(batches, model, *, error=None, **kwargs):
        """Replace distributed token counting with the single-process result."""
        del model, kwargs
        if error is not None:
            raise error
        local = base_trainer_module.count_loss_token(batches)
        return False, local, {key: value.item() for key, value in local.items()}

    monkeypatch.setattr(base_trainer_module, "prepare_loss_token_counts", prepare_counts)
    # VLMTrainer's loop does not mark compile steps.
    monkeypatch.setattr(module, "mark_compile_step_begin", lambda *args, **kwargs: None, raising=False)

    def run(trainer, micro_batches):
        driver = trainer
        if wrapper_cls is not None:
            driver = object.__new__(wrapper_cls)
            driver.base = trainer
        type(driver).train_step(driver, iter([micro_batches]))

    return run


def test_rl_train_step_accepts_uncollated_feature_lists(monkeypatch):
    from veomni.trainer.base_rl_trainer import BaseRLTrainer
    from veomni.utils import loss_utils

    monkeypatch.setattr(base_trainer_module, "synchronize", lambda: None)
    monkeypatch.setattr(base_trainer_module, "mark_compile_step_begin", lambda *args, **kwargs: None)
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    monkeypatch.setattr(loss_utils, "all_reduce", lambda value, op: value)
    recorded = {}
    trainer = object.__new__(BaseRLTrainer)
    trainer.__dict__.update(_accumulating_trainer([], recorded).__dict__)
    seen = []

    def forward_backward(features):
        assert isinstance(features, list)
        seen.append(features)
        loss = torch.tensor(1.0)
        return loss, {"foundation_loss": loss}, {}

    trainer.forward_backward_step = forward_backward
    batches = [[{"labels": torch.tensor([-100, 2])}, {"labels": torch.tensor([-100, 3, 4])}]]
    trainer.train_step(iter([batches]))
    assert seen == batches
    assert trainer.micro_batches_token_len["foundation_tokens"].item() == 3
    assert recorded["loss"] == pytest.approx(1.0)


def test_reported_aux_metric_does_not_scale_with_gradient_accumulation(run_train_step, identity_loss):
    """The reported metric is the mean over the step's micro batches, not their sum.

    The two dicts are reduced differently in the same loop: losses are summed,
    because ``mean_global_loss`` has already weighted each by its share of the
    step's tokens, while a metric carries no such weight and is averaged. Summing
    it instead would report it N times too large — plausible-looking, correctly
    signed, and off by a configuration-dependent factor. Three micro batches, so
    the expectation also separates the mean from a hard-coded halving.
    """
    aux_values = [6.0, 9.0, 12.0]
    lm_losses = [1.0, 2.0, 3.0]
    outputs = [_Output(torch.tensor(lm), {"indexer_kl": torch.tensor(aux)}) for lm, aux in zip(lm_losses, aux_values)]
    recorded = {}
    trainer = _accumulating_trainer(outputs, recorded)
    micro_batches = [{"labels": torch.tensor([[1, 2, -100, 4]])} for _ in aux_values]

    run_train_step(trainer, micro_batches)

    # mean(6, 9, 12) == 9.0; the unreduced sum would report 27.0.
    assert recorded["aux_metrics"]["indexer_kl"] == pytest.approx(9.0)
    assert "indexer_kl" not in recorded["loss_dict"], "the metric must not reach the loss channel"
    # The loss terms, by contrast, must still be summed: each already carries
    # its token-share weight, so their sum is the step's mean loss.
    assert recorded["loss_dict"]["foundation_loss"] == pytest.approx(sum(lm_losses))
    assert recorded["loss"] == pytest.approx(sum(lm_losses))


def test_single_micro_batch_reports_the_metric_unscaled(run_train_step, identity_loss):
    """The N == 1 case, which the averaging must leave alone."""
    recorded = {}
    outputs = [_Output(torch.tensor(1.0), {"indexer_kl": torch.tensor(6.0)})]
    trainer = _accumulating_trainer(outputs, recorded)

    run_train_step(trainer, [{"labels": torch.tensor([[1, 2, -100, 4]])}])

    assert recorded["aux_metrics"]["indexer_kl"] == pytest.approx(6.0)


def test_unpacked_list_micro_batch_still_runs(run_train_step, identity_loss):
    recorded = {}
    trainer = _accumulating_trainer([_Output(torch.tensor(1.0), {"indexer_kl": torch.tensor(6.0)})], recorded)
    run_train_step(trainer, [[{"labels": torch.tensor([[1, 2]])}]])
    assert recorded["aux_metrics"]["indexer_kl"] == pytest.approx(6.0)


def test_aux_metric_averages_only_non_padding_micro_batches(run_train_step, identity_loss):
    recorded = {}
    trainer = _accumulating_trainer([], recorded)

    def forward(micro_batch):
        value = micro_batch["metric"]
        metrics = {} if micro_batch.get("padding_flag", False) else {"indexer_kl": torch.tensor(value)}
        return torch.tensor(0.0), {}, metrics

    trainer.forward_backward_step = forward
    micro_batches = [
        {"labels": torch.tensor([[1]]), "metric": 6.0},
        {"labels": torch.tensor([[1]]), "metric": 99.0, "padding_flag": True},
        {"labels": torch.tensor([[1]]), "metric": 12.0},
    ]
    run_train_step(trainer, micro_batches)
    assert recorded["aux_metrics"]["indexer_kl"] == pytest.approx(9.0)


def test_padding_does_not_replace_last_real_reshard_or_allreduce_step(run_train_step, identity_loss):
    trainer = _accumulating_trainer([], {})
    calls = []
    trainer.model_reshard = lambda step, count: calls.append(("reshard", step, count))
    trainer._configure_hsdp_allreduce = lambda step, count: calls.append(("allreduce", step, count))
    trainer.forward_backward_step = lambda batch: (torch.tensor(0.0), {}, {})
    batches = [{"labels": torch.tensor([1])}, {"labels": torch.tensor([2])}, {"padding_flag": True}]
    run_train_step(trainer, batches)
    assert calls == [("reshard", 0, 2), ("allreduce", 0, 2), ("reshard", 1, 2), ("allreduce", 1, 2)]


def test_step_begin_label_mask_is_reflected_in_global_loss_denominator(run_train_step, identity_loss):
    recorded = {}
    trainer = _accumulating_trainer([], recorded)

    def mask_one_label(micro_batches):
        micro_batches[0]["labels"][0, 1] = -100

    trainer.on_step_begin = lambda micro_batches=None, **_kwargs: mask_one_label(micro_batches)
    trainer.forward_backward_step = lambda _batch: (
        trainer.micro_batch_token_len["foundation_tokens"]
        / trainer.global_micro_batches_token_len["foundation_tokens"],
        {},
        {},
    )
    batches = [{"labels": torch.tensor([[-100, 2, 3]])}, {"labels": torch.tensor([[-100, 4, 5]])}]
    run_train_step(trainer, batches)
    assert trainer.global_micro_batches_token_len["foundation_tokens"] == 3
    assert recorded["loss"] == pytest.approx(1.0)


@pytest.mark.parametrize("owner", ["text", "vlm"])
def test_composed_sft_preflight_uses_wrapper_callback(monkeypatch, owner, identity_loss):
    module, wrapper_cls = _TRAIN_STEP_OWNERS[owner]

    def prepare_counts(batches, model, *, error=None, **kwargs):
        del model, kwargs
        if error is not None:
            raise error
        local = base_trainer_module.count_loss_token(batches)
        return False, local, {key: value.item() for key, value in local.items()}

    monkeypatch.setattr(base_trainer_module, "prepare_loss_token_counts", prepare_counts)
    monkeypatch.setattr(module, "mark_compile_step_begin", lambda *_args, **_kwargs: None, raising=False)
    recorded = {}
    trainer = _accumulating_trainer([], recorded)
    wrapper = object.__new__(wrapper_cls)
    wrapper.base = trainer
    calls = []
    trainer.on_step_begin = lambda **_: calls.append("base")

    def begin(micro_batches):
        calls.append("wrapper")
        micro_batches[0]["labels"][0, 1] = -100

    wrapper.on_step_begin = begin
    trainer.forward_backward_step = lambda _batch: (
        trainer.micro_batch_token_len["foundation_tokens"]
        / trainer.global_micro_batches_token_len["foundation_tokens"],
        {},
        {},
    )
    batches = [{"labels": torch.tensor([[-100, 2, 3]])}, {"labels": torch.tensor([[-100, 4, 5]])}]
    wrapper.train_step(iter([batches]))
    assert calls == ["wrapper"]
    assert trainer.global_micro_batches_token_len["foundation_tokens"] == 3
    assert recorded["loss"] == pytest.approx(1.0)

    def fail(**_kwargs):
        raise ValueError("wrapper callback failed")

    wrapper.on_step_begin = fail
    with pytest.raises(ValueError, match="wrapper callback failed"):
        wrapper.train_step(iter([[{"labels": torch.tensor([[-100, 2]])}]]))
    assert trainer.state.global_step == 1

    def replace_hook(_model):
        wrapper.on_step_begin = lambda **_kwargs: calls.append("replaced")

    trainer._reset_async_activation_offload_if_enabled = replace_hook
    wrapper.on_step_begin = lambda **_kwargs: calls.append("stale")
    wrapper.train_step(iter([[{"labels": torch.tensor([[-100, 2]])}]]))
    assert calls[-1] == "replaced"


def test_metric_emitted_by_some_micro_batches_is_averaged_over_all_of_them(run_train_step, identity_loss):
    """The documented consequence of dividing by the step's micro-batch count.

    A key only some micro batches emit is still divided by all of them, so a
    partial emission reads low rather than being silently rescaled to look
    complete. Callers are told to emit a key on every micro batch or none.
    """
    recorded = {}
    outputs = [
        _Output(torch.tensor(1.0), {"indexer_kl": torch.tensor(6.0)}),
        _Output(torch.tensor(1.0), {}),
    ]
    trainer = _accumulating_trainer(outputs, recorded)
    micro_batches = [{"labels": torch.tensor([[1, 2, -100, 4]])} for _ in outputs]

    run_train_step(trainer, micro_batches)

    assert recorded["aux_metrics"]["indexer_kl"] == pytest.approx(3.0)


def test_a_step_without_aux_metrics_reports_an_empty_dict(run_train_step, identity_loss):
    """Every other model in the repo takes this path; it must not report a stray key."""
    recorded = {}
    outputs = [_PlainOutput(torch.tensor(1.0))]
    trainer = _accumulating_trainer(outputs, recorded)

    run_train_step(trainer, [{"labels": torch.tensor([[1, 2, -100, 4]])}])

    assert recorded["aux_metrics"] == {}


def _environ_meter_callback(env_metrics=None, lr=None):
    """``EnvironMeterCallback`` reduced to what ``on_step_end`` reads."""
    callback = object.__new__(trace_callback_module.EnvironMeterCallback)
    callback.parallel_state = SimpleNamespace(fsdp_group=None)
    callback.start_time = time.time()
    callback.lora_config = None
    callback.freeze_vit = None
    callback.trainer = SimpleNamespace(
        environ_meter=SimpleNamespace(step=lambda delta_time, global_step, **kwargs: dict(env_metrics or {})),
        model=SimpleNamespace(lr_scheduler=None if lr is None else SimpleNamespace(get_last_lr=lambda: [lr])),
    )
    return callback


def test_reserved_names_match_what_the_callback_publishes_itself(monkeypatch):
    """Keeps the reserved set from going stale as the callback gains metrics.

    Derives the callback-owned names rather than restating them: every
    ``training/`` name that did not come from ``loss_dict`` was put there by the
    callback or by the environ meter it merges, which is exactly the set an
    auxiliary key must not collide with. Adding a metric to ``on_step_end``
    without extending ``RESERVED_TRAINING_METRIC_NAMES`` fails here.
    """
    monkeypatch.setattr(trace_callback_module, "all_reduce", lambda value, group=None: value)
    # Mirrors the ``training/``-prefixed keys of ``helper.EnvironMeter.step``. The
    # unprefixed ones it also emits (mfu, flops, memory) land in another namespace
    # and cannot collide, so one stands in for all of them.
    env_metrics = {"training/avg_effective_len": 1.0, "training/avg_sample_seq_len": 2.0, "mfu": 0.5}
    callback = _environ_meter_callback(env_metrics=env_metrics, lr=3.0)
    loss_dict = {"foundation_loss": 2.0}

    callback.on_step_end(TrainerState(global_step=1), loss=2.0, loss_dict=loss_dict, grad_norm=0.5)

    published = {
        key.removeprefix("training/")
        for key in (*callback.trainer.step_train_metrics, *callback.trainer.step_env_metrics)
        if key.startswith("training/")
    }
    assert published - set(loss_dict) == set(RESERVED_TRAINING_METRIC_NAMES)


def test_environ_meter_publishes_aux_metric_beside_the_losses(monkeypatch):
    """``training/indexer_kl`` is what reaches wandb, and no consumer needs ``*_loss``.

    ``EnvironMeterCallback.on_step_end`` — not the wandb callback — is what
    prefixes the names, and it treats them as opaque, so a metric arriving in its
    own dict still lands next to the losses. The ``*_loss`` convention is required
    only by ``mean_global_loss``, which never sees an auxiliary key.
    """
    monkeypatch.setattr(trace_callback_module, "all_reduce", lambda value, group=None: value)
    callback = _environ_meter_callback()

    callback.on_step_end(
        TrainerState(global_step=1),
        loss=2.0,
        loss_dict={"foundation_loss": 2.0},
        grad_norm=0.5,
        aux_metrics={"indexer_kl": 9.0},
    )

    assert callback.trainer.step_train_metrics["training/indexer_kl"] == pytest.approx(9.0)
    assert callback.trainer.step_train_metrics["training/foundation_loss"] == pytest.approx(2.0)
    assert callback.trainer.step_env_metrics["training/indexer_kl"] == pytest.approx(9.0)


@pytest.mark.parametrize("aux_metrics", [None, {}], ids=["none", "empty"])
def test_environ_meter_tolerates_a_step_without_aux_metrics(monkeypatch, aux_metrics):
    """Callbacks predate the parameter, and the trainers that never fill it still call it."""
    monkeypatch.setattr(trace_callback_module, "all_reduce", lambda value, group=None: value)
    callback = _environ_meter_callback()

    callback.on_step_end(
        TrainerState(global_step=1),
        loss=2.0,
        loss_dict={"foundation_loss": 2.0},
        grad_norm=0.5,
        aux_metrics=aux_metrics,
    )

    assert callback.trainer.step_train_metrics["training/foundation_loss"] == pytest.approx(2.0)
    assert callback.trainer.step_train_metrics["training/grad_norm"] == pytest.approx(0.5)


def test_trim_wandb_config_keys_flattens_and_caps_key_length():
    """Flattened keys stay <= ``max_len``, short paths are kept verbatim, and collisions never overwrite."""
    import hashlib

    trim = trace_callback_module._trim_wandb_config_keys
    long_leaf = "very_long_configuration_field_name_exceeding_wandb_key_limit"
    cfg = {
        "short": 1,
        "level_one_segment": {
            "level_two_segment_name": {
                long_leaf: "value",
                "ok": True,
            }
        },
        "empty": {},
    }
    trimmed = trim(cfg, max_len=64)
    assert trimmed["short"] == 1
    assert trimmed["empty"] == {}
    assert trimmed["level_one_segment.level_two_segment_name.ok"] is True
    assert len(trimmed) == 4
    assert all(len(k) <= 64 for k in trimmed)
    assert "value" in trimmed.values()

    # Deeply nested inline module configs whose parent path alone exceeds max_len
    # are flattened and hash-trimmed to <= max_len with no overwrites.
    inline_cfg = {
        "short": "kept",
        "model_config": {
            "modules": {
                "qwen3_text_encoder": {
                    "accelerator": {
                        "fsdp_config": {
                            "mixed_precision": {
                                "enable": True,
                                "param_dtype": "bf16",
                            }
                        }
                    }
                }
            }
        },
    }
    flat_inline = trim(inline_cfg, max_len=64)
    assert flat_inline["short"] == "kept"
    assert len(flat_inline) == 3
    assert set(flat_inline.values()) == {"kept", True, "bf16"}
    assert all(len(k) <= 64 for k in flat_inline)

    # A short key whose exact flattened path equals a long key's primary hash candidate
    # must survive verbatim while the long key gets a disambiguated key.
    long_full = f"a.{'p' * 64}.x"
    alias = f"{'p' * 55}_{hashlib.sha1(long_full.encode()).hexdigest()[:6]}"
    collision = trim({"a": {"p" * 64: {"x": 1}, alias: 2}}, max_len=64)
    assert len(collision) == 2
    assert collision[f"a.{alias}"] == 2
    assert set(collision.values()) == {1, 2}
    assert all(len(k) <= 64 for k in collision)


def test_tqdm_callback_includes_efficiency_metrics_from_step_env_metrics():
    """``TqdmCallback`` appends MFU / TFLOPs / step_time from ``step_env_metrics`` when present."""
    from unittest.mock import MagicMock

    trainer = SimpleNamespace(
        step_train_metrics={"training/total_loss": 1.25},
        step_env_metrics={
            "training/mfu(%)": 42.5,
            "training/tflops_per_gpu": 310.2,
            "flops_achieved(T)": 2481.6,
            "training/step_time(s)": 1.5,
            "ignored_metric": 99.0,
        },
    )
    cb = trace_callback_module.TqdmCallback(trainer)
    cb.data_loader_tqdm = MagicMock()

    cb.on_step_end(TrainerState(global_step=1))

    cb.data_loader_tqdm.set_postfix_str.assert_called_once_with(
        "total_loss: 1.25, mfu(%): 42.50, tflops_per_gpu: 310.20, flops_achieved(T): 2481.60, step_time(s): 1.50",
        refresh=False,
    )
    cb.data_loader_tqdm.update.assert_called_once()


def test_tensorboard_callback_lazy_noop_when_disabled(monkeypatch, tmp_path):
    """Disabled TensorBoard must never import ``torch.utils.tensorboard``."""
    import sys

    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    trainer = SimpleNamespace(
        args=SimpleNamespace(
            train=SimpleNamespace(
                global_rank=0,
                tensorboard=SimpleNamespace(enable=False, dir=None),
                checkpoint=SimpleNamespace(output_dir=str(tmp_path)),
            )
        ),
        step_env_metrics={"training/total_loss": 1.0},
    )
    cb = trace_callback_module.TensorBoardTraceCallback(trainer)
    cb.on_train_begin(TrainerState(global_step=0))
    cb.on_step_end(TrainerState(global_step=1))
    cb.on_train_end(TrainerState(global_step=1))
    assert cb.writer is None


def test_tensorboard_callback_logs_scalars_and_closes(monkeypatch, tmp_path):
    """Enabled TensorBoard creates the default log dir, logs scalar/0-d tensors, skips bools/strings, and closes."""
    import sys
    import types

    events = []

    class FakeSummaryWriter:
        def __init__(self, log_dir):
            self.log_dir = log_dir
            self.flushed = False
            self.closed = False

        def add_scalar(self, tag, value, step):
            events.append((tag, value, step))

        def flush(self):
            self.flushed = True

        def close(self):
            self.closed = True

    fake_tb = types.ModuleType("torch.utils.tensorboard")
    fake_tb.SummaryWriter = FakeSummaryWriter
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", fake_tb)

    trainer = SimpleNamespace(
        args=SimpleNamespace(
            train=SimpleNamespace(
                global_rank=0,
                tensorboard=SimpleNamespace(enable=True, dir=None),
                checkpoint=SimpleNamespace(output_dir=str(tmp_path)),
            )
        ),
        step_env_metrics={
            "training/total_loss": 1.25,
            "consumed_chunk_num": 8,
            "tensor_scalar": torch.tensor(2.5),
            "tensor_vec": torch.tensor([1.0, 2.0]),
            "flag": True,
            "tensor_flag": torch.tensor(True),
            "label": "ignored",
        },
    )
    cb = trace_callback_module.TensorBoardTraceCallback(trainer)
    cb.on_train_begin(TrainerState(global_step=0))
    writer = cb.writer
    assert writer is not None
    assert writer.log_dir == str(tmp_path / "tensorboard")
    assert (tmp_path / "tensorboard").is_dir()

    cb.on_step_end(TrainerState(global_step=3))
    assert events == [
        ("training/total_loss", 1.25, 3),
        ("consumed_chunk_num", 8.0, 3),
        ("tensor_scalar", 2.5, 3),
    ]

    cb.on_train_end(TrainerState(global_step=3))
    assert writer.flushed and writer.closed
    assert cb.writer is None


def test_tensorboard_callback_missing_dependency_raises(monkeypatch, tmp_path):
    """Enabling TensorBoard without ``tensorboard`` installed raises a clear ImportError."""
    import sys

    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    trainer = SimpleNamespace(
        args=SimpleNamespace(
            train=SimpleNamespace(
                global_rank=0,
                tensorboard=SimpleNamespace(enable=True, dir=str(tmp_path / "tb")),
                checkpoint=SimpleNamespace(output_dir=str(tmp_path)),
            )
        ),
    )
    cb = trace_callback_module.TensorBoardTraceCallback(trainer)
    with pytest.raises(ImportError, match="pip install tensorboard"):
        cb.on_train_begin(TrainerState(global_step=0))


def test_tensorboard_config_rejects_non_bool_enable():
    """TensorBoardConfig rejects string/non-bool values for ``enable`` (e.g. YAML ``enable: "false"``)."""
    from veomni.arguments import TensorBoardConfig

    assert TensorBoardConfig().enable is False
    assert TensorBoardConfig(enable=True).enable is True
    for bad in ("false", "true", 0, 1, None):
        with pytest.raises(ValueError, match="train.tensorboard.enable must be a boolean"):
            TensorBoardConfig(enable=bad)


def test_tensorboard_callback_registers_and_unregisters_atexit(monkeypatch, tmp_path):
    """Writer close hook is registered with atexit for crash safety and unregistered on normal close."""
    import atexit
    import sys
    import types

    registered = []
    unregistered = []
    monkeypatch.setattr(atexit, "register", lambda fn: registered.append(fn))
    monkeypatch.setattr(atexit, "unregister", lambda fn: unregistered.append(fn))

    class FakeSummaryWriter:
        def __init__(self, log_dir):
            self.log_dir = log_dir
            self.flushes = 0
            self.closes = 0

        def flush(self):
            self.flushes += 1

        def close(self):
            self.closes += 1

    fake_tb = types.ModuleType("torch.utils.tensorboard")
    fake_tb.SummaryWriter = FakeSummaryWriter
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", fake_tb)

    trainer = SimpleNamespace(
        args=SimpleNamespace(
            train=SimpleNamespace(
                global_rank=0,
                tensorboard=SimpleNamespace(enable=True, dir=str(tmp_path / "tb")),
                checkpoint=SimpleNamespace(output_dir=str(tmp_path)),
            )
        ),
    )
    cb = trace_callback_module.TensorBoardTraceCallback(trainer)
    cb.on_train_begin(TrainerState(global_step=0))
    writer = cb.writer
    assert registered == [cb._close_writer]

    # Simulate exception exit where on_train_end is skipped and atexit triggers _close_writer
    registered[0]()
    assert writer.flushes == 1 and writer.closes == 1
    assert cb.writer is None
    assert unregistered == [cb._close_writer]

    # Calling again (e.g. from on_train_end) is a no-op
    cb.on_train_end(TrainerState(global_step=1))
    assert writer.flushes == 1 and writer.closes == 1
