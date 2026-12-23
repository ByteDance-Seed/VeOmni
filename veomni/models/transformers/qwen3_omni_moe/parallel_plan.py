from torch.distributed._tensor import Shard

from ....distributed.parallel_plan import ParallelPlan


def get_parallel_plan():
    """Return the expert-parallel plan for Qwen3-Omni-MoE (thinker only).

    Thinker experts use stacked 3-D weight tensors (num_experts, out, in),
    so EP shards along dim-0 (the expert dimension).

    NOTE: Talker training is not supported yet. Only thinker EP is planned here.
    """
    ep_plan = {
        "thinker.model.language_model.layers.*.mlp.experts.gate_up_proj": Shard(0),
        "thinker.model.language_model.layers.*.mlp.experts.down_proj": Shard(0),
    }
    parallel_plan = ParallelPlan(
        extra_parallel_plan={
            "ep": ep_plan,
        }
    )
    return parallel_plan


def get_thinker_parallel_plan():
    ep_plan = {
        "model.language_model.layers.*.mlp.experts.gate_up_proj": Shard(0),
        "model.language_model.layers.*.mlp.experts.down_proj": Shard(0),
    }
    return ParallelPlan(extra_parallel_plan={"ep": ep_plan})


def get_text_parallel_plan():
    ep_plan = {
        "layers.*.mlp.experts.gate_up_proj": Shard(0),
        "layers.*.mlp.experts.down_proj": Shard(0),
    }
    return ParallelPlan(extra_parallel_plan={"ep": ep_plan})
