"""Unit tests for the :class:`OmniTrainer` orchestration pieces that need no process group."""

from __future__ import annotations

import dataclasses
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.accelerated.omni_model.omni_model_runtime import OmniModelRuntime
from veomni.models.seed_omni.accelerated.omni_module.omni_module_runtime import ModuleRuntime
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.trainer.callbacks.base import TrainerState
from veomni.trainer.omni.omni_trainer import OmniTrainer, cascade_module_reshard


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_the_export_stage_reaches_every_module_checkpoint_manager():
    """``train_end`` is what lets a manager drop the optimizer before the final
    export, so the stage ``CheckpointCallback`` passes must survive the fan-out."""
    managers = {name: MagicMock() for name in ("a", "b")}
    module_runtimes = {}
    for name, manager in managers.items():
        runtime = ModuleRuntime.__new__(ModuleRuntime)
        runtime.checkpoint = manager
        module_runtimes[name] = runtime
    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.model = OmniModelRuntime.__new__(OmniModelRuntime)
    trainer.model.module_runtimes = module_runtimes
    state = TrainerState(global_step=2)

    trainer.save_hf_or_lora(state, stage="train_end")

    for manager in managers.values():
        manager.save_hf_or_lora.assert_called_once_with(state, stage="train_end")


@pytest.mark.parametrize(
    ("micro_step", "num_micro_steps", "expected"),
    [(0, 1, None), (0, 3, False), (1, 3, None), (2, 3, True)],
)
def test_cascade_module_reshard_keeps_params_gathered_between_micro_steps(micro_step, num_micro_steps, expected):
    runtimes = {"a": MagicMock(), "b": MagicMock()}

    cascade_module_reshard(runtimes, micro_step, num_micro_steps)

    for runtime in runtimes.values():
        if expected is None:
            runtime._model_reshard.assert_not_called()
        else:
            runtime._model_reshard.assert_called_once_with(expected)


def _accumulate_grads(num_micro_steps: int, step_mean: bool | None = None) -> torch.Tensor:
    weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))

    def forward(micro_batch):
        loss = (weight * micro_batch["x"]).pow(2).mean()
        return {"loss": loss, "losses": {}}

    module_runtimes: dict[str, SimpleNamespace] = {}
    if step_mean is not None:
        module = SimpleNamespace()
        module.loss_is_step_mean = step_mean
        # `unwrap_module_chain` returns a `BaseMixin` unchanged and otherwise
        # follows `.module`, so a plain object with the flag is enough here.
        module_runtimes["m"] = SimpleNamespace(model=module)

    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.model = SimpleNamespace(forward=forward, module_runtimes=module_runtimes)
    trainer.args = SimpleNamespace(train=SimpleNamespace(enable_batch_invariant_mode=False))
    trainer.model_fwd_context = nullcontext()
    trainer.model_bwd_context = nullcontext()
    trainer.preforward = lambda micro_batch: micro_batch

    # A fresh batch per micro-step: ``forward_backward_step`` clears the dict it is
    # handed once the backward has consumed it, so reusing one would feed the
    # second step an empty dict and raise KeyError('x').
    for _ in range(num_micro_steps):
        trainer.forward_backward_step({"x": torch.tensor([3.0, -1.0])}, num_micro_steps=num_micro_steps)
    return weight.grad


def test_gradient_accumulation_averages_micro_batch_gradients():
    """Accumulating N copies of one micro-batch must match a single step on it."""
    torch.testing.assert_close(_accumulate_grads(2), _accumulate_grads(1))


def test_a_step_mean_module_is_not_averaged_again():
    """A module that normalizes by the step's sample count already emits the step
    mean from every micro-batch, so dividing its backward by ``num_micro_steps``
    would shrink the gradient by exactly that factor. The flag is what tells the
    two conventions apart; without it the dLLM path trains ``M`` times too slow."""
    step_mean = _accumulate_grads(3, step_mean=True)
    per_micro = _accumulate_grads(3, step_mean=False)

    torch.testing.assert_close(step_mean, per_micro * 3)


def test_a_graph_mixing_loss_conventions_is_refused():
    """The graph's losses are summed into one tensor before the backward, so one
    scale cannot serve both conventions. Refusing beats silently mis-scaling one
    of them."""
    trainer = OmniTrainer.__new__(OmniTrainer)

    def _module(flag: bool) -> SimpleNamespace:
        return SimpleNamespace(model=SimpleNamespace(loss_is_step_mean=flag))

    trainer.model = SimpleNamespace(module_runtimes={"step": _module(True), "micro": _module(False)})

    with pytest.raises(RuntimeError, match="mixes loss conventions"):
        trainer._graph_loss_is_step_mean()


def test_loss_free_modules_are_excluded_from_loss_convention_check():
    """Feature-producing modules with ``emits_loss = False`` (such as a standalone
    vision tower) do not participate in the loss-convention agreement check."""
    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.model = SimpleNamespace(
        module_runtimes={
            "vision": SimpleNamespace(model=SimpleNamespace(emits_loss=False, loss_is_step_mean=False)),
            "backbone": SimpleNamespace(model=SimpleNamespace(emits_loss=True, loss_is_step_mean=True)),
        }
    )
    assert trainer._graph_loss_is_step_mean() is True

    trainer.model = SimpleNamespace(
        module_runtimes={
            "vision": SimpleNamespace(model=SimpleNamespace(emits_loss=False, loss_is_step_mean=False)),
        }
    )
    assert trainer._graph_loss_is_step_mean() is False


def test_an_exhausted_iterator_does_not_count_a_step():
    """``train`` catches the ``StopIteration`` and runs ``epoch_end``, whose
    checkpoints (and a later resume) read ``global_step``."""
    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.state = TrainerState(global_step=3)

    with pytest.raises(StopIteration):
        trainer.train_step(iter(()))

    assert trainer.state.global_step == 3


def test_async_activation_offload_is_reset_only_on_modules_that_enable_it(monkeypatch):
    def _module(enable_async: bool) -> SimpleNamespace:
        offload_config = SimpleNamespace(enable_async_activation=enable_async)
        return SimpleNamespace(
            args=SimpleNamespace(accelerator=SimpleNamespace(offload_config=offload_config)),
            model=MagicMock(),
        )

    runtimes = {"offloaded": _module(True), "plain": _module(False)}
    reset = MagicMock()
    monkeypatch.setattr("veomni.trainer.omni.omni_trainer.reset_async_activation_offload", reset)
    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.model = SimpleNamespace(module_runtimes=runtimes)

    trainer._reset_async_activation_offload_if_enabled()

    reset.assert_called_once_with(runtimes["offloaded"].model)


def test_the_trainer_refuses_a_model_with_nothing_to_train(monkeypatch):
    monkeypatch.setattr("veomni.trainer.omni.omni_trainer.build_omni_model_runtime_args", MagicMock())
    monkeypatch.setattr(
        "veomni.trainer.omni.omni_trainer.build_omni_model_runtime",
        MagicMock(return_value=SimpleNamespace(optimizer=None)),
    )
    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.args = SimpleNamespace(train=SimpleNamespace(training_task="online_training"))

    with pytest.raises(ValueError, match="every module is frozen"):
        trainer._build_model_runtime()


def test_an_offline_embedding_run_may_build_no_optimizer(monkeypatch):
    """Every module is frozen in ``offline_embedding``, so it trains nothing by design."""
    monkeypatch.setattr("veomni.trainer.omni.omni_trainer.build_omni_model_runtime_args", MagicMock())
    built = SimpleNamespace(optimizer=None)
    monkeypatch.setattr("veomni.trainer.omni.omni_trainer.build_omni_model_runtime", MagicMock(return_value=built))
    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.args = SimpleNamespace(train=SimpleNamespace(training_task="offline_embedding"))

    assert trainer._build_model_runtime() is built


@pytest.mark.parametrize(("managers", "saves"), [((None, None), False), ((None, object()), True)])
def test_a_trainer_saves_model_state_only_if_some_module_has_a_checkpoint_manager(managers, saves):
    """``offline_embedding`` freezes every module, so none has a manager and a step is only the cursor."""
    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.model = SimpleNamespace(
        module_runtimes={f"m{i}": SimpleNamespace(checkpoint=manager) for i, manager in enumerate(managers)}
    )

    assert trainer.saves_model_state is saves


@pytest.mark.parametrize(
    ("step_has_model_state", "run_saves_model_state", "match"),
    [(False, True, "holds no model state"), (True, False, "holds model state")],
)
def test_a_step_from_the_other_kind_of_run_is_refused_before_any_module_loads(
    tmp_path, step_has_model_state, run_saves_model_state, match
):
    """``load_path: auto`` takes the newest complete step in ``output_dir``, so a training run sharing it with an
    ``offline_embedding`` run would otherwise adopt a cursor-only step and fail on a missing module checkpoint."""
    from veomni.checkpoint import layout

    step = str(tmp_path / "global_step_10")
    layout.write_manifest(step, global_step=10, world_size=1, model_state=step_has_model_state)
    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.args = SimpleNamespace(train=SimpleNamespace(checkpoint=SimpleNamespace(load_path=step)))
    manager = object() if run_saves_model_state else None
    trainer.model = MagicMock(module_runtimes={"m": SimpleNamespace(checkpoint=manager)})

    with pytest.raises(ValueError, match=match):
        trainer.load()
    trainer.model.load.assert_not_called()

    layout.write_manifest(step, global_step=10, world_size=1, model_state=run_saves_model_state)
    trainer.load()
    trainer.model.load.assert_called_once_with()


def test_the_offline_cache_writer_opens_after_the_trainer_state_is_restored(monkeypatch):
    """``on_train_begin`` hands the writer its saved shard position; opening first would reject the resumed cache."""
    monkeypatch.setattr("veomni.trainer.omni.omni_trainer.synchronize", MagicMock())
    calls = []
    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(local_rank=0, num_train_epochs=0),
        data=SimpleNamespace(dataloader=SimpleNamespace(use_background_prefetcher=False)),
        train_steps=1,
    )
    trainer.start_step = trainer.start_epoch = 0
    trainer.on_train_begin = lambda: calls.append("on_train_begin")
    trainer.on_train_end = lambda: calls.append("on_train_end")
    trainer.offline_cache_writer = MagicMock()
    trainer.offline_cache_writer.open.side_effect = lambda: calls.append("open")
    trainer.offline_cache_writer.finalize.side_effect = lambda: calls.append("finalize")
    trainer.destroy_distributed = MagicMock()

    trainer.train()

    assert calls == ["on_train_begin", "open", "on_train_end", "finalize"]


def test_offline_cache_step_writes_every_micro_batch_without_autograd():
    """The writer gets the items ``forward`` returns: an FSDP2 input cast hands the graph copies to encode."""
    grad_enabled = []

    def forward(micro_batch):
        grad_enabled.append(torch.is_grad_enabled())
        copies = [
            [dataclasses.replace(item, meta=dict(item.meta)) for item in s] for s in micro_batch["conversation_list"]
        ]
        for sample in copies:
            for item in sample:
                item.value = f"encoded-{item.value}"
                item.meta["cache"] = "vae"
        return {"loss": None, "losses": {}, "conversation_list": copies}

    micro_batches = [
        {"conversation_list": [[ConversationItem(type="image", value=name, role="user", meta={})]]}
        for name in ("a", "b")
    ]
    items_before = [mb["conversation_list"][0][0] for mb in micro_batches]

    trainer = OmniTrainer.__new__(OmniTrainer)
    # `module_runtimes` is always present on the real runtime; the step-context hook walks it.
    trainer.model = SimpleNamespace(forward=forward, module_runtimes={})
    trainer.args = SimpleNamespace(train=SimpleNamespace(seed=42, enable_batch_invariant_mode=False))
    trainer.model_fwd_context = nullcontext()
    trainer.state = TrainerState(global_step=0)
    trainer.offline_cache_writer = MagicMock()
    trainer.on_step_begin = MagicMock()
    trainer.on_step_end = MagicMock()
    trainer.sync_before_train_step = MagicMock()
    trainer.model_reshard = MagicMock()
    trainer.preforward = lambda micro_batch: micro_batch

    trainer.offline_cache_step(iter([micro_batches]))

    assert grad_enabled == [False, False]
    saved = [c.args[0] for c in trainer.offline_cache_writer.save_conversation_list.call_args_list]
    assert [len(s) == 1 and len(s[0]) == 1 for s in saved] == [True, True]
    assert [(item.value, item.meta) for item in items_before] == [("a", {}), ("b", {})]
    assert [(s[0][0].value, s[0][0].meta) for s in saved] == [
        ("encoded-a", {"cache": "vae"}),
        ("encoded-b", {"cache": "vae"}),
    ]
    assert trainer.state.global_step == 1
    trainer.on_step_end.assert_called_once_with(loss=0.0, loss_dict={}, grad_norm=0.0)
