"""Compare one official Cosmos3 bf16 forward with the SeedOmni modules.

The official ``Cosmos3OmniPipeline`` packs one conditional text-to-video step.
This script records that forward, then runs ``cosmos3_mot`` / ``cosmos3_flow_connector``
on the same weights and the same bf16 activations. Each row is a bitwise check.
A layer row feeds the official layer its own input, so a mismatch is that block
and not drift from an earlier block.

Example
-------
CUDA_VISIBLE_DEVICES=0 \\
PYTHONPATH=/tmp/cosmos3-pkgs:/tmp/diffusers/src:. \\
../Open-VeOmni/.venv/bin/python scripts/inference/align_cosmos3_bf16.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from diffusers import Cosmos3OmniPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

from veomni.models.seed_omni.modules.cosmos3.core.latent_patch import patchify_latent
from veomni.models.seed_omni.modules.cosmos3.core.mot_rope import (
    build_latent_position_ids,
    build_text_position_ids,
)
from veomni.models.seed_omni.modules.cosmos3.core.timestep_embedder import add_time_conditioning
from veomni.models.seed_omni.modules.cosmos3.flow_connector.configuration import Cosmos3FlowConnectorConfig
from veomni.models.seed_omni.modules.cosmos3.flow_connector.modeling import Cosmos3FlowConnector
from veomni.models.seed_omni.modules.cosmos3.mot.configuration import Cosmos3MotConfig
from veomni.models.seed_omni.modules.cosmos3.mot.modeling import Cosmos3Mot


EAGER_OPS = {
    "attn_implementation": "eager",
    "rms_norm_implementation": "eager",
    "rotary_pos_emb_implementation": "eager",
}


def _report(rows: list[tuple[str, torch.Tensor, torch.Tensor]]) -> None:
    print(f"{'stage':<42} {'max_abs':>12} {'mean_abs':>12} {'bf16_mismatch':>18} bitwise")
    for name, ours, official in rows:
        if tuple(ours.shape) != tuple(official.shape):
            print(f"{name:<42} shape {tuple(ours.shape)} != {tuple(official.shape)}")
            continue
        left = ours.detach().float().cpu().reshape(-1)
        right = official.detach().float().cpu().reshape(-1)
        diff = (left - right).abs()
        left_bf = left.to(torch.bfloat16)
        right_bf = right.to(torch.bfloat16)
        mismatched = int((left_bf.view(torch.int16) != right_bf.view(torch.int16)).sum())
        print(
            f"{name:<42} {float(diff.max()):12.3e} {float(diff.mean()):12.3e} "
            f"{mismatched:>10}/{left.numel():<6} {mismatched == 0}"
        )


def _load_ours(official: torch.nn.Module, config: dict) -> tuple[Cosmos3Mot, Cosmos3FlowConnector, torch.nn.Embedding]:
    rope = config.get("rope_scaling") or {}
    mot = Cosmos3Mot(
        Cosmos3MotConfig(
            hidden_size=config["hidden_size"],
            num_hidden_layers=config["num_hidden_layers"],
            num_attention_heads=config["num_attention_heads"],
            num_key_value_heads=config["num_key_value_heads"],
            head_dim=config["head_dim"],
            intermediate_size=config["intermediate_size"],
            hidden_act=config["hidden_act"],
            rms_norm_eps=config["rms_norm_eps"],
            attention_bias=config["attention_bias"],
            qk_norm_for_text=config["qk_norm_for_text"],
            qk_norm_for_diffusion=config["qk_norm_for_diffusion"],
            use_und_k_norm_for_gen=config.get("use_und_k_norm_for_gen", False),
            rope_theta=config["rope_theta"],
            mrope_section=rope.get("mrope_section", [24, 20, 20]),
            mrope_interleaved=rope.get("mrope_interleaved", True),
            base_fps=config["base_fps"],
            enable_fps_modulation=config["enable_fps_modulation"],
            temporal_compression_factor=4,
            unified_3d_mrope_temporal_modality_margin=config["unified_3d_mrope_temporal_modality_margin"],
            latent_patch_size=config["latent_patch_size"],
            ops_implementation=EAGER_OPS,
        )
    )
    flow = Cosmos3FlowConnector(
        Cosmos3FlowConnectorConfig(
            hidden_size=config["hidden_size"],
            patch_latent_dim=config["patch_latent_dim"],
            latent_patch_size=config["latent_patch_size"],
            timestep_scale=config["timestep_scale"],
        )
    )
    official_state = official.state_dict()
    mot.load_state_dict({key: official_state[key] for key in mot.state_dict()}, strict=True)
    flow_state = {
        key: official_state[key]
        for key in flow.state_dict()
        if key.startswith(("proj_in.", "proj_out.", "time_embedder."))
    }
    missing, unexpected = flow.load_state_dict(flow_state, strict=False)
    missing = [key for key in missing if key.startswith(("proj_in.", "proj_out.", "time_embedder."))]
    if missing or unexpected:
        raise RuntimeError(f"flow connector load missing={missing} unexpected={unexpected}")
    device = official.embed_tokens.weight.device
    dtype = official.embed_tokens.weight.dtype
    mot.to(device=device, dtype=dtype).eval()
    flow.to(device=device, dtype=dtype).eval()
    # Official keeps the timestep MLP in fp32. Restore that copy so the bf16 cast does not round it.
    flow.time_embedder.to(dtype=torch.float32)
    flow.time_embedder.load_state_dict(official.time_embedder.state_dict())
    return mot, flow, official.embed_tokens


def _official_conditional(
    pipe: Cosmos3OmniPipeline,
    *,
    prompt: str,
    negative_prompt: str,
    num_frames: int,
    height: int,
    width: int,
    fps: float,
    seed: int,
) -> dict[str, torch.Tensor | int | list]:
    device = pipe._get_execution_device()
    cond_ids, _ = pipe.tokenize_prompt(
        prompt,
        negative_prompt,
        num_frames=num_frames,
        height=height,
        width=width,
        fps=fps,
    )
    text = pipe._prepare_text_segment(cond_ids, device=device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents, _, _, fps_vision, _, vision_mask, _, _, _, _, _, _ = pipe.prepare_latents(
        num_frames=num_frames,
        height=height,
        width=width,
        fps=fps,
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    vision = pipe._prepare_vision_segment(
        input_vision_tokens=latents,
        has_image_condition=False,
        mrope_offset=text["vision_start_temporal_offset"],
        vision_fps=fps_vision,
        curr=text["und_len"],
        device=device,
        condition_frame_indexes=[],
    )
    pipe.scheduler.set_timesteps(35, device=device)
    timestep = pipe.scheduler.timesteps[0]
    vision_timesteps = torch.full(
        (vision["num_noisy_vision_tokens"],),
        int(timestep),
        device=device,
        dtype=torch.float32,
    )
    position_ids = torch.cat([text["text_mrope_ids"], vision["vision_mrope_ids"]], dim=1)
    return {
        "input_ids": text["input_ids"],
        "text_indexes": text["text_indexes"],
        "position_ids": position_ids,
        "und_len": text["und_len"],
        "sequence_length": text["und_len"] + vision["num_vision_tokens"],
        "latents": latents,
        "vision_token_shapes": vision["vision_token_shapes"],
        "vision_sequence_indexes": vision["vision_sequence_indexes"],
        "vision_mse_loss_indexes": vision["vision_mse_loss_indexes"],
        "vision_timesteps": vision_timesteps,
        "vision_noisy_frame_indexes": vision["vision_noisy_frame_indexes"],
        "text_mrope_ids": text["text_mrope_ids"],
        "vision_mrope_ids": vision["vision_mrope_ids"],
        "timestep": timestep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="/mnt/hdfs/veomni/models/Nvidia/Cosmos3-Nano")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.model_path)
    prompt = json.dumps(json.loads((root / "assets/example_t2v_prompt.json").read_text()))
    negative = json.dumps(json.loads((root / "assets/negative_prompt.json").read_text()))
    transformer_config = json.loads((root / "transformer/config.json").read_text())

    pipe = Cosmos3OmniPipeline.from_pretrained(
        str(root),
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        enable_safety_checker=False,
        local_files_only=True,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=10.0, use_karras_sigmas=False
    )
    pipe.transformer.eval()
    inv_freq = pipe.transformer.rotary_emb.inv_freq
    head_dim = int(transformer_config["head_dim"])
    rope_theta = float(transformer_config["rope_theta"])
    steps = torch.arange(0, head_dim, 2, dtype=torch.float32, device=inv_freq.device) / head_dim
    fresh_inv_freq = 1.0 / (rope_theta**steps)
    print(
        f"official inv_freq dtype={inv_freq.dtype} "
        f"max_abs_vs_fp32={float((inv_freq.float() - fresh_inv_freq).abs().max()):.3e}"
    )
    packed = _official_conditional(
        pipe,
        prompt=prompt,
        negative_prompt=negative,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        fps=args.fps,
        seed=args.seed,
    )

    layers: list[dict[str, torch.Tensor]] = []
    rope_out: dict[str, torch.Tensor] = {}

    def remember_rope(_module, _inputs, output):
        cos, sin = output
        rope_out["cos"] = cos.detach()
        rope_out["sin"] = sin.detach()

    def remember_layer(index: int):
        def pre(_module, inputs):
            und, gen, rope = inputs
            layers.append(
                {
                    "und": und.detach(),
                    "gen": gen.detach(),
                    "cos_und": rope[0].detach(),
                    "sin_und": rope[1].detach(),
                    "cos_gen": rope[2].detach(),
                    "sin_gen": rope[3].detach(),
                }
            )

        def post(_module, _inputs, output):
            layers[index]["und_out"] = output[0].detach()
            layers[index]["gen_out"] = output[1].detach()

        return pre, post

    pipe.transformer.rotary_emb.register_forward_hook(remember_rope)
    for index, layer in enumerate(pipe.transformer.layers):
        pre, post = remember_layer(index)
        layer.register_forward_pre_hook(pre)
        layer.register_forward_hook(post)

    with torch.inference_mode():
        official_preds, _, _ = pipe.transformer(
            input_ids=packed["input_ids"],
            text_indexes=packed["text_indexes"],
            position_ids=packed["position_ids"],
            und_len=packed["und_len"],
            sequence_length=packed["sequence_length"],
            vision_tokens=[packed["latents"].to(dtype=pipe.transformer.dtype)],
            vision_token_shapes=packed["vision_token_shapes"],
            vision_sequence_indexes=packed["vision_sequence_indexes"],
            vision_mse_loss_indexes=packed["vision_mse_loss_indexes"],
            vision_timesteps=packed["vision_timesteps"],
            vision_noisy_frame_indexes=packed["vision_noisy_frame_indexes"],
            return_dict=False,
        )
    print(
        f"official forward  prompt_tokens={packed['und_len']}  "
        f"vision_tokens={packed['vision_token_shapes']}  timestep={int(packed['timestep'])}  "
        f"velocity_std={float(official_preds[0].float().std()):.4f}"
    )

    mot, flow, embed = _load_ours(pipe.transformer, transformer_config)
    device = embed.weight.device
    dtype = embed.weight.dtype
    rows: list[tuple[str, torch.Tensor, torch.Tensor]] = []

    with torch.inference_mode():
        ids = packed["input_ids"]
        rows.append(("embed_tokens", embed(ids), pipe.transformer.embed_tokens(ids)))

        timestep = packed["vision_timesteps"][:1].to(device=device, dtype=torch.float32)
        scale = float(transformer_config["timestep_scale"])
        # The release keeps this MLP in fp32. Compare that output, not a bf16 round-trip.
        official_time = pipe.transformer.time_embedder(pipe.transformer.time_proj(timestep * scale))
        our_time = flow.time_embedder(timestep * scale)
        rows.append(("time_embed", our_time, official_time))

        latent = packed["latents"][0].to(dtype=dtype)
        our_rows = patchify_latent(latent, (transformer_config["latent_patch_size"],) * 2)
        our_hidden = flow.proj_in(our_rows)
        our_hidden = add_time_conditioning(
            our_hidden, packed["timestep"], flow.time_embedder, flow.config.timestep_scale
        )
        official_gen = layers[0]["gen"]
        rows.append(("proj_in+time vs layer0 gen", our_hidden, official_gen))

        text_ids = packed["text_mrope_ids"]
        our_text_ids = build_text_position_ids(int(packed["und_len"]), device=device)
        rows.append(("text position ids", our_text_ids, text_ids))
        grid_t, grid_h, grid_w = packed["vision_token_shapes"][0]
        our_vision_ids = build_latent_position_ids(
            grid_t,
            grid_h,
            grid_w,
            fps=args.fps,
            base_fps=transformer_config["base_fps"],
            temporal_compression_factor=4,
            enable_fps_modulation=True,
            temporal_offset=float(packed["und_len"])
            + float(transformer_config["unified_3d_mrope_temporal_modality_margin"]),
            device=device,
        )
        rows.append(("vision position ids", our_vision_ids, packed["vision_mrope_ids"]))

        official_pos = packed["position_ids"].to(device)
        our_cos, our_sin = mot.rotary_emb(official_pos)
        official_cos = rope_out["cos"].squeeze(0)
        official_sin = rope_out["sin"].squeeze(0)
        rows.append(("rope cos on official ids", our_cos, official_cos))
        rows.append(("rope sin on official ids", our_sin, official_sin))

        first_break = None
        for index, record in enumerate(layers):
            und_out, gen_out = mot.layers[index](
                record["und"].to(dtype=dtype),
                record["gen"].to(dtype=dtype),
                und_rope=(record["cos_und"], record["sin_und"]),
                gen_rope=(record["cos_gen"], record["sin_gen"]),
            )
            rows.append((f"layer {index:02d} und", und_out, record["und_out"]))
            rows.append((f"layer {index:02d} gen", gen_out, record["gen_out"]))
            if first_break is None and not torch.equal(gen_out, record["gen_out"]):
                first_break = index
                our_norm = mot.layers[index].input_layernorm_moe_gen(record["gen"].to(dtype=dtype))
                official_norm = pipe.transformer.layers[index].input_layernorm_moe_gen(record["gen"])
                rows.append((f"layer {index:02d} gen rmsnorm", our_norm, official_norm))
                our_attn_und, our_attn_gen = mot.layers[index].self_attn(
                    mot.layers[index].input_layernorm(record["und"].to(dtype=dtype)),
                    our_norm,
                    und_rope=(record["cos_und"], record["sin_und"]),
                    gen_rope=(record["cos_gen"], record["sin_gen"]),
                )
                official_attn_und, official_attn_gen = pipe.transformer.layers[index].self_attn(
                    pipe.transformer.layers[index].input_layernorm(record["und"]),
                    official_norm,
                    (record["cos_und"], record["sin_und"], record["cos_gen"], record["sin_gen"]),
                )
                rows.append((f"layer {index:02d} attn und", our_attn_und, official_attn_und))
                rows.append((f"layer {index:02d} attn gen", our_attn_gen, official_attn_gen))

        our_final = mot.norm_moe_gen(layers[-1]["gen_out"].to(dtype=dtype))
        official_final = pipe.transformer.norm_moe_gen(layers[-1]["gen_out"])
        rows.append(("final gen norm", our_final, official_final))
        our_velocity = flow.proj_out(our_final)
        official_velocity = pipe.transformer.proj_out(official_final)
        rows.append(("proj_out", our_velocity, official_velocity))

    _report(rows)
    if first_break is None:
        print("layer blocks match the official bf16 forward when given its inputs")
    else:
        print(f"first gen-layer mismatch is layer {first_break}")


if __name__ == "__main__":
    main()
