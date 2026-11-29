import argparse
import os

import torch
import torch.distributed as dist
from PIL import Image

from veomni.arguments.arguments_types import AcceleratorConfig, OpsImplementationConfig
from veomni.distributed.parallel_state import clear_parallel_state, init_parallel_state_from_config
from veomni.models.diffusers.minimax_h3_image.inference import MiniMaxH3ImagePipeline
from veomni.utils.device import get_device_type, get_dist_comm_backend, set_device
from veomni.utils.import_utils import is_flash_attn_2_available


def run_examples(cp_size: int, rank: int) -> None:
    use_flash = cp_size == 1 and get_device_type() != "cpu" and is_flash_attn_2_available()
    ops = OpsImplementationConfig(
        attn_implementation="flash_attention_2" if use_flash else "eager",
        moe_implementation="eager",
        cross_entropy_loss_implementation="eager",
        rms_norm_implementation="eager",
        gated_mlp_implementation="eager",
        rotary_pos_emb_implementation="eager",
        load_balancing_loss_implementation="eager",
        rms_norm_gated_implementation="eager",
        causal_conv1d_implementation="eager",
        chunk_gated_delta_rule_implementation="eager",
    )
    pipe = MiniMaxH3ImagePipeline.from_pretrained(
        "pretrained_models/MiniMax-H3-Image",
        torch_dtype=torch.bfloat16,
        ops_implementation=ops,
    )
    image = pipe(
        prompt="A quiet mountain lake at sunrise, photorealistic, wide angle",
        height=2048,
        width=2048,
        seed=0,
    )
    if rank == 0:
        image.save("t2i.png")

    reference_path = "reference.png"
    if os.path.isfile(reference_path):
        with Image.open(reference_path) as reference:
            image = pipe(
                prompt="<Picture 1> The same character, now standing in a snowy forest at night",
                height=2048,
                width=2048,
                references=[reference],
                seed=0,
            )
        if rank == 0:
            image.save("edit.png")
    elif rank == 0:
        print(f"Skipping edit example: {reference_path} not found.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run H3-Image text-to-image and editing examples.")
    parser.add_argument("--ulysses-size", type=int, default=1)
    parser.add_argument("--cp-size", type=int, default=1)
    args = parser.parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if min(args.cp_size, args.ulysses_size) < 1 or world_size != args.cp_size * args.ulysses_size:
        parser.error("Launch with exactly cp_size × ulysses_size processes and positive sizes.")
    if world_size == 1:
        run_examples(cp_size=1, rank=0)
        return

    device_type = get_device_type()
    if device_type != "cpu":
        set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo" if device_type == "cpu" else get_dist_comm_backend())
    try:
        accelerator = AcceleratorConfig(cp_size=args.cp_size, ulysses_size=args.ulysses_size)
        init_parallel_state_from_config(accelerator, name="base")
        run_examples(cp_size=args.cp_size, rank=dist.get_rank())
    finally:
        dist.destroy_process_group()
        clear_parallel_state()


if __name__ == "__main__":
    main()
