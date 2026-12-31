"""BAGEL flow loss and accumulation-window token counts with replicated SP inputs."""

import pytest
import torch
import torch.distributed as dist

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.launch_utils import spawn_with_rendezvous
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.models.seed_omni import OmniConfig, OmniModel
from veomni.models.seed_omni.modules.bagel.flow_connector.modeling import BagelFlowConnector, BagelFlowConnectorConfig
from veomni.models.seed_omni.modules.bagel.sources import BAGEL_CONTEXT_KEY, BAGEL_SIGLIP_CONTEXT, BAGEL_VAE_CONTEXT
from veomni.models.seed_omni.modules.bagel.vae.processing import BAGEL_VAE_POSTERIOR
from veomni.models.seed_omni.utils.conversation import _IMG_TAG_KEY, _OMNI_TOKEN_LEN, ConversationItem
from veomni.utils.loss_utils import OmniLossAccumulator, scale_omni_micro_batch_loss


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
_DECODE = "bagel_flow_connector.decode_velocity"


def _flow():
    flow = BagelFlowConnector(
        BagelFlowConnectorConfig(hidden_size=8, z_channels=2, latent_patch_size=2, max_latent_size=4)
    )
    generator = torch.Generator().manual_seed(13)
    for param in flow.llm2vae.parameters():
        torch.nn.init.normal_(param, std=0.1, generator=generator)
    return flow


def test_flow_precount_before_targets_exist():
    flow = _flow()
    gen = {BAGEL_CONTEXT_KEY: BAGEL_VAE_CONTEXT, _IMG_TAG_KEY: "gen"}
    online = ConversationItem("image", torch.zeros(3, 32, 32), meta={**gen, _OMNI_TOKEN_LEN: 4})
    edit = ConversationItem("image", online.value, meta={**online.meta, _IMG_TAG_KEY: "edit"})
    cached = ConversationItem("image", torch.zeros(2, 2, 4, 6), meta={**gen, BAGEL_VAE_POSTERIOR: True})
    latent = ConversationItem("image", torch.zeros(2, 4, 4), meta=gen)
    dummy = ConversationItem("image", online.value, is_dummy=True, meta=online.meta)
    batches = [{"conversation_list": [[online, edit, dummy]]}, {"conversation_list": [[cached], [latent]]}]
    assert flow.count_loss_tokens("embed_latent", batches) is None
    assert flow.count_loss_tokens("decode_velocity", batches) == 4 + 6 + 4
    assert flow.count_loss_tokens("decode_velocity", [{}, {"conversation_list": []}]) == 0


def test_flow_generation_token_length_matches_latent_patches():
    flow = _flow()
    meta = {BAGEL_CONTEXT_KEY: BAGEL_VAE_CONTEXT, _IMG_TAG_KEY: "gen", _OMNI_TOKEN_LEN: 4}
    item = ConversationItem("image", torch.zeros(2, 8, 8), meta=meta)
    with pytest.raises(ValueError, match=rf"{_OMNI_TOKEN_LEN}=4.*16.*image_stride"):
        flow.embed_latent_pre(conversation_list=[[item]])

    item.meta[_OMNI_TOKEN_LEN] = 16
    assert flow.embed_latent_pre(conversation_list=[[item]])["latents"].shape[0] == 16


def _batch(length):
    generator = torch.Generator().manual_seed(length)
    hidden, target = torch.randn(2, length, 8, generator=generator)
    image = ConversationItem("image", hidden, meta={"flow_velocity_target": target})
    dummy = ConversationItem("image", hidden, is_dummy=True, meta={"flow_velocity_target": torch.ones(1, 8)})
    return {"conversation_list": [[image, dummy]]}


@pytest.mark.parametrize(
    "routing, expected",
    [
        ({BAGEL_CONTEXT_KEY: BAGEL_SIGLIP_CONTEXT, _IMG_TAG_KEY: "gen"}, 0),
        ({BAGEL_CONTEXT_KEY: BAGEL_VAE_CONTEXT, _IMG_TAG_KEY: "edit"}, 0),
        ({}, 5),
    ],
)
def test_flow_velocity_target_routing(routing, expected):
    flow = _flow()
    batch = _batch(5)
    batch["conversation_list"][0][0].meta.update(routing)
    count = flow.count_loss_tokens("decode_velocity", [batch])
    inputs = flow.decode_velocity_pre(**batch)
    out = flow.decode_velocity_post(**flow.decode_velocity(**inputs))
    assert (count, out["_loss_tokens"]) == (expected, expected)


def _check_window(lengths, *, distributed=False):
    flow = _flow()
    graph = [{"from": _DECODE, "to": "end"}]
    model = OmniModel(OmniConfig({"bagel_flow_connector": {}}, {"train": graph}, {}), {"bagel_flow_connector": flow})
    batches = [_batch(n) for n in lengths]
    window = model.count_loss_tokens(batches)
    assert window == {_DECODE: 8}

    # Compare each global mean and the accumulated gradient to an unsharded eight-token decode.
    items = [_batch(n)["conversation_list"][0][0] for n in (5, 3)]
    hidden = torch.cat([item.value for item in items])
    target = torch.cat([item.meta["flow_velocity_target"] for item in items])
    mse = (flow.llm2vae(hidden) - target).square().mean(dim=-1)
    reference_grads = torch.autograd.grad(mse.mean(), flow.llm2vae.parameters())
    accumulator = OmniLossAccumulator(loss_reduction="token_mean", num_micro_steps=3)
    total = 0
    expected_losses = (torch.tensor(0.0), mse[:5].mean(), mse[5:].mean())
    for batch, n, expected in zip(batches, (0, 5, 3), expected_losses, strict=True):
        out = model(batch)
        count = out["loss_tokens"][_DECODE]
        torch.testing.assert_close(count, torch.tensor(n))
        assert model.count_loss_tokens([batch]) == {_DECODE: count}
        total += count
        torch.testing.assert_close(out["loss"], expected)
        losses = {**out["losses"], "aux": torch.tensor(1.0)}
        scaled, counts = scale_omni_micro_batch_loss(
            out["loss"] + 1,
            losses,
            {_DECODE: count.clone(), "aux": 1},
            loss_reduction="token_mean",
            num_micro_steps=3,
            window_loss_tokens={**window, "aux": 3},
        )
        accumulator.update(out["loss"] + 1, losses, counts)
        count.add_(999)  # The reported count must not alias the reducer's saved tensors.
        scaled.backward()
        if n == 0:
            assert torch.count_nonzero(flow.llm2vae.weight.grad) == 0
    assert total == window[_DECODE]
    assert accumulator.finalize()[1][_DECODE] == pytest.approx(mse.mean().item())
    for param, ref in zip(flow.llm2vae.parameters(), reference_grads, strict=True):
        if distributed:
            dist.all_reduce(param.grad)
            param.grad.div_(dist.get_world_size())
        torch.testing.assert_close(param.grad, ref)


def test_flow_token_mean_accumulation():
    _check_window((0, 5, 3))


def _flow_worker(rank, endpoint):
    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=2)
    try:
        with use_parallel_state(_init_parallel_state(dp_shard_size=1, ulysses_size=2, device_type="cpu", name="sp")):
            _check_window((0, 5, 3), distributed=True)
        with use_parallel_state(_init_parallel_state(dp_size=2, dp_shard_size=2, device_type="cpu", name="dp")):
            _check_window((0, 5, 0) if rank == 0 else (0, 0, 3), distributed=True)
    finally:
        dist.destroy_process_group()
        clear_parallel_state()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
def test_flow_loss_tokens_sp_and_dp():
    spawn_with_rendezvous(_flow_worker, nprocs=2)
