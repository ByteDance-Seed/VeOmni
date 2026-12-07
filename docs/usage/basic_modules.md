# Basic Modules

## Usage
1. **Install VeOmni**  
    Please refer to [Install](../get_started/installation/install.md) for detailed instructions.

2. **Run Example Script**  
   Verify training startup: (need download the dataset first)

    Use the text trainer entry point:
    ```bash
    bash train.sh tasks/train_text.py configs/text/qwen2_5.yaml
    ```

3. **Create Custom Task Directory**  
    [`train_text.py`](https://github.com/ByteDance-Seed/VeOmni/blob/main/tasks/train_text.py) can be used for most of task pre-training and post-training tasks, you can just modify the train config to complete your task. However, if you want to create a new task, you can copy the `train_text.py` file from the `tasks` directory and modify it. like [`tasks/train_vlm.py`](https://github.com/ByteDance-Seed/VeOmni/blob/main/tasks/train_vlm.py)

4. **Launch Custom Training**  
    You can overwrite the default arguments in train yaml by passing them to the script.
    ```bash
    bash train.sh tasks/your_train_script.py \
        $CONFIG.yaml \
        --model.model_path your_path_to_model \
        --data.train_path your_path_to_dataset \
        --train.checkpoint.output_dir your_path_to_save_checkpoints \
        --train.wandb.project your_project_name \
        --train.wandb.name your_experiment_name
    ```

## Arguments
**Default Parameter Access**:  
VeOmni offers a unified argument management system, which can be easily extended to support custom arguments. About the default arguments explanation, you can refer to the [Config arguments Explanation](arguments.md). A basic argument example is defined in [`arguments_types.py`](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/arguments/arguments_types.py).

```python
from dataclasses import dataclass, field
from veomni.arguments import DataArguments, ModelArguments, TrainingArguments, parse_args, VeOmniArguments

@dataclass
class Arguments(VeOmniArguments):
    model: "ModelArguments" = field(default_factory=ModelArguments)
    data: "DataArguments" = field(default_factory=DataArguments)
    train: "TrainingArguments" = field(default_factory=TrainingArguments)

if __name__ == "__main__":
    args = parse_args(Arguments)
    print(args.model.optimizer.lr)  # Access default arguments
```

**Custom Parameter Extension**:  
you can extend the default arguments by creating a new class that inherits from the existing class.
```python
@dataclass
class CustomTrainingArguments(TrainingArguments):
    enable_xxx: bool = field(
        default=False,
        metadata={"help": "Enable me if necessary."},
    )

@dataclass
class Arguments(VeOmniArguments):
    model: "ModelArguments" = field(default_factory=ModelArguments)
    data: "DataArguments" = field(default_factory=DataArguments)
    train: "CustomTrainingArguments" = field(default_factory=CustomTrainingArguments)
```

## Parallel State
VeOmni uses PyTorch DeviceMesh to manage multidimensional parallel topologies.
`init_parallel_state_from_config` registers a state under a logical name,
while `use_parallel_state` scopes operations that need to resolve the current
process groups. The topology comes straight off `model.accelerator`, so no call
site restates it. See [Local Parallel State Registry and Scoping](../design/local_parallel_state.md)
for the registry, topology-cache, and teardown rules.

More details about torch device mesh, you can refer to the [Getting Started with DeviceMesh](https://pytorch.org/tutorials/recipes/distributed_device_mesh.html).

- source code [veomni/distributed/parallel_state.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/distributed/parallel_state.py).

```python
from veomni.distributed.parallel_state import (
    get_parallel_state,
    get_parallel_state_by_name,
    init_parallel_state_from_config,
    use_parallel_state,
)

# Reads dp / tp / pp / cp / ulysses / extra-parallel sizes, the FSDP mode and
# async ulysses off the config; see `model.accelerator.*` for each knob.
init_parallel_state_from_config(args.model.accelerator, name="base")

parallel_state = get_parallel_state()
assert parallel_state is get_parallel_state_by_name("base")

with use_parallel_state("base"):
    output = model(input_ids)

# Access dp state
dp_mesh = parallel_state.dp_mesh
dp_group = parallel_state.dp_group

# Access sp state
sp_group = parallel_state.sp_group
sp_rank = parallel_state.sp_rank

# Access tp state
tp_group = parallel_state.tp_group
tp_mesh = parallel_state.tp_mesh
```

## Dataset
VeOmni registers five dataset builders in [veomni/data/dataset.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/data/dataset.py):

1. `mapping` — mapping-style datasets (default for small datasets)
2. `iterable` — iterable datasets (recommended for large datasets)
3. `interleave` — interleaved mapping or iterable multisource datasets
4. `energon` — Megatron-Energon datasets
5. `veomni_weighted_multisource` — weighted multisource iterable datasets

```python
from veomni.data import build_dataset
train_dataset = build_dataset(
    dataset_name=args.data.dataset_name,
    transform=transform,
    seed=args.train.seed,
    **asdict(args.data)
)
```

### LeRobot datasets

Export a LeRobot v3.0 dataset to episode-level Parquet for use with the
`mapping` or `iterable` builder. Run the converter in a separate Python
environment with `lerobot==0.4.4` installed, since LeRobot and VeOmni require
different versions of `datasets`.

```bash
python scripts/multimodal/convert_data/lerobot_to_parquet.py \
    --repo-id hud-evals/datavendor-test-lerobot \
    --revision 508001e80f0907ef1d24755ea61db06e4a52450b \
    --root ./lerobot-source \
    --episodes 1 \
    --output episode-1.parquet
```

Pass `--root` to select where LeRobot reads or downloads the source dataset.
The `--revision` option selects the Hub revision for downloads. The converter
creates missing output directories.

By default, each row contains one complete episode. The `state`, `action`,
`index`, `frame_index`, `timestamp`, and `task_index` sequences share the same
timestep axis. Each `task_index` refers to an entry in that row's `tasks` list.
Additional one-dimensional `float32` features are stored under `observations`.
Single-component vectors are stored as one-element lists per timestep.

For video-backed cameras, each `videos` entry is a `{path, start, end}` window
for the camera at the same position in `video_keys`. The path is relative to the
LeRobot dataset root. Resolve it against the current root when loading media,
so the root can move with its video directory intact. The half-open
`[start, end)` range is in seconds on the shared MP4 timeline. Add an episode
timestep's timestamp to the camera window's `start` to locate that frame.
Image-backed cameras store PNG sequences in `images` under their original camera
names. The converter supports three-channel RGB camera metadata and reports
unsupported depth or grayscale streams.

In the VeOmni environment, read the file and decode each video window at the
episode's frame rate to keep the frames aligned with the actions.

```python
from pathlib import Path

from veomni.data import build_dataset
from veomni.data.seed_omni.utils.video import load_video

dataset = build_dataset("mapping", train_path="episode-1.parquet")
episode = dataset[0]
task = episode["tasks"][episode["task_index"][0]]
action_chunk = episode["action"][:8]
source_root = Path("./lerobot-source")

for key, window in zip(episode["video_keys"], episode["videos"], strict=True):
    video_ref = {**window, "path": str(source_root / window["path"])}
    payload, _ = load_video(video_ref, fps=episode["fps"])
    assert len(payload.video) == len(episode["action"]), key
```

Each episode stays intact when VeOmni shuffles rows. A recipe can select
observation windows and action chunks within that row and apply its own padding,
masks, and preprocessing. The exporter preserves the original episode timeline.

To reproduce the video alignment check, run this in the LeRobot environment
after exporting episode 1 with the command above. The check decodes the first
and last referenced frames for each camera and compares them with the frames
returned by LeRobot for the same timesteps.

```python
import pyarrow.parquet as pq
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import decode_video_frames

source = LeRobotDataset(
    "hud-evals/datavendor-test-lerobot", root="./lerobot-source", episodes=[1], video_backend="pyav"
)
[episode] = pq.read_table("episode-1.parquet").to_pylist()
first, last = source[0], source[len(source) - 1]
for key, window in zip(episode["video_keys"], episode["videos"], strict=True):
    timestamps = [window["start"] + episode["timestamp"][i] for i in (0, -1)]
    assert all(window["start"] <= timestamp < window["end"] for timestamp in timestamps)
    frames = decode_video_frames(source.root / window["path"], timestamps, source.tolerance_s, backend="pyav")
    torch.testing.assert_close(frames, torch.stack([first[key], last[key]]))
```

Use `--layout frame` for one row per timestep with inline PNGs and the original
`observation.state` and `action` columns. This layout serves frame-level consumers
and uses more disk space for video-backed cameras. Use the episode layout for
recipes that require access to neighboring timesteps.

### Interleave Dataset
To use interleave dataset, pass a `dataset.yaml` file path to the `data.train_path` argument. The argument management system will parse the file and build the interleave dataset based on `data.datasets_type`.

An example of `dataset.yaml` file: [configs/multimodal/data/tulu_sharegpt4v_llavavideo_voiceassistant.yaml](https://github.com/ByteDance-Seed/VeOmni/blob/main/configs/multimodal/data/tulu_sharegpt4v_llavavideo_voiceassistant.yaml).

Example usage:

1. InterleavedMappingDataset
```bash
bash train.sh tasks/train_vlm.py configs/multimodal/qwen3_vl/qwen3_vl_moe.yaml \
    --data.train_path configs/multimodal/data/tulu_sharegpt4v_llavavideo_voiceassistant.yaml \
    --data.datasets_type mapping \
```

2. InterleavedIterableDataset
```bash
bash train.sh tasks/train_vlm.py configs/multimodal/qwen3_vl/qwen3_vl_moe.yaml \
    --data.train_path configs/multimodal/data/tulu_sharegpt4v_llavavideo_voiceassistant.yaml \
    --data.datasets_type iterable \
```

#### Schema alignment requirement

`interleave` builds each source with its own schema and then combines them through
`datasets.interleave_datasets`, which requires the per-source schemas to be aligned:
every column shared between sources must have a compatible type (a text-only source
without `images` is fine — the column is null-padded in that source). Mixing sources whose
media columns differ in *type* — e.g. `images` as path strings in one source and as
embedded image entries (`[{"bytes": ..., "path": ...}]`) in another — fails with
`ValueError: The features can't be aligned ...` before training starts, with the
source names and the recovery options appended to the error.

Two ways to resolve it:

1. Normalize the sources to the same schema during preprocessing. For media columns,
   path strings and raw binary (`Value("binary")`) columns are accepted by every VeOmni
   image loader. The embedded-image feature the error message spells out — the
   `[{"bytes": ..., "path": ...}]` list — is also accepted by the multimodal
   `veomni/data/multimodal/image_utils.py::load_image` that `tasks/train_vlm.py` VLM
   jobs use, but not yet by the SeedOmni loader
   (`veomni/data/seed_omni/utils/image.py`), which only takes path strings, `bytes`, and
   `PIL.Image.Image`.
2. Set `data.multisource_datasets_type: veomni_weighted_multisource` **and**
   `data.datasets_type: iterable`. The weighted multisource dataset is an iterable
   stream without `__len__`, so the default `datasets_type: mapping` makes step
   computation fail; VeOmni's own weighted sampler then interleaves the sources
   without schema alignment.

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/qwen3_vl/qwen3_vl_moe.yaml \
    --data.train_path configs/multimodal/data/tulu_sharegpt4v_llavavideo.yaml \
    --data.multisource_datasets_type veomni_weighted_multisource \
    --data.datasets_type iterable
```

The example config sets neither sampler key, so it runs the defaults described below;
set `level` / `stopping_strategy` in the multisource YAML to control the mixture.

The sampler switch is not a drop-in equivalent of `interleave`:

- it supports a single `const` schedule only — a `changing` schedule in the
  multisource YAML raises;
- `dataset_repeat: true` is ignored (warned); set `stopping_strategy:
  never_exhausted` in the multisource YAML instead;
- its `level` and `stopping_strategy` default to `sample` / `first_exhausted`,
  which stops the mixture as soon as the first source runs dry. Set them
  explicitly — the Qwen3-VL / SeedOmni multisource configs use `level: token`
  with `stopping_strategy: all_exhausted`.

### Train Steps Computation

`args.compute_train_steps` is used to compute the number of training steps. without this, the train steps will be computed incorrectly.

If your dataset is iterable, you are recommended to add data.train_size (the token you want to consume) or data.train_sample (the sample you want to consume) to the config file, the `train_steps` will approximate to

1. when dyn_bsz enabled:
`train_size / (global_batch_size * max_seq_len)` (without any warm strategy).

2. when dyn_bsz disabled:
`train_sample / dataloader_batch_size` (without any warm strategy).

If your dataset is mapping, you are recommended to pass `len(train_dataset)` to the `train_steps` to compute the correct train steps.

```python
dataset_length = None if not hasattr(train_dataset, "__len__") else len(train_dataset)
if args.data.datasets_type == "mapping":
    dataset_length = dataset_length / args.model.accelerator.dp_size
args.compute_train_steps(dataset_length)
train_steps = args.train_steps
```

### Custom Datasets
VeOmni is a flexible framework that supports custom datasets. You can implement your own dataset function and use it with VeOmni by registering it to the dataset registry.

Examples in [veomni/data/dataset.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/data/dataset.py).
```python
@DATASET_REGISTRY.register("custom")
def build_custom_dataset(
    train_path: str,
    transform: Optional[Callable] = None,
    namespace: Literal["train", "test"] = "train",
    seed: int = 42,
    source_name: Optional[str] = None,
    **kwargs,
)-> Dataset:
    # Implement your custom dataset logic
    pass
```

### Data Transform (Preprocess)

#### Text Transform
The text transforms are registered in [veomni/data/data_transform.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/data/data_transform.py):

1. `plaintext` → `process_plaintext_example`
2. `conversation` → `process_conversation_example`
3. `dpo` → `process_dpo_example`
4. `classification` → `process_classification_example`

**Pretrain Example**:  
```python
from veomni.data import build_data_transform
from veomni.models import build_tokenizer

tokenizer = build_tokenizer(args.model.tokenizer_path)
# Can replace with the following code if you want to use the AutoTokenizer from transformers.
# tokenizer = AutoTokenizer.from_pretrained(args.model.tokenizer_path)

transform = build_data_transform(
    "plaintext",
    tokenizer=tokenizer,
    max_seq_len=args.data.max_seq_len,
    text_keys=args.data.text_keys,
)
```

**SFT Example**: (building the template by hand — inside a trainer you read `self.model.chat_template`, which the model runtime already built; see [Chat Template](#chat-template))
```python
from veomni.data import build_data_transform
from veomni.data.chat_template import build_chat_template

chat_template = build_chat_template(args.model.chat_template, tokenizer)
transform = build_data_transform(
    "conversation",
    chat_template=chat_template,
    max_seq_len=args.data.max_seq_len,
    text_keys=args.data.text_keys,
)
```

#### Multimodal Transform
VeOmni offers unified multimodal transform functions in [veomni/data/data_transform.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/data/data_transform.py):

1. `process_sample_qwen_vl` for Qwen2-VL, Qwen2.5-VL, Qwen3-VL, and Qwen3.5
2. `process_sample_qwen_omni` for Qwen2.5-Omni and Qwen3-Omni-MoE

Example usage in `_build_data_transform` in [veomni/trainer/vlm_trainer.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/vlm_trainer.py) — the runtime already owns the processor and template:
```python
from veomni.data import build_data_transform

transform = build_data_transform(
    model.config.model_type,
    processor=model.processor,
    chat_template=model.chat_template,
    position_id_func=model.get_position_id_func(),
    **args.data.mm_configs,
)
```

The position_id_func is used to generate the position ids for the input sequence. For example, `get_rope_index` in qwen-vl series.

Multimodal dataset transform follows the similar pipeline:
1. conversation preprocess (build the same data structure from different data format) [preprocess.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/data/multimodal/preprocess.py)
2. build conversation with multimodal sequence (pad special tokens manually or using chat_template | processor)
3. tokenize the input sequence
4. add position_ids and multimodal mask


### Chat Template
VeOmni default supports several chat templates, text-only and multimodal alike, all registered in [veomni/data/chat_template.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/data/chat_template.py) and built by name through the single `build_chat_template` entrypoint.

In a training job you do not call it yourself: the model runtime builds the template named by `model.chat_template` right after it loads the preprocessor, and exposes it as `model.chat_template` for the data transform to read. Leave `chat_template` unset when the job needs none — plaintext and diffusion data carry no conversation to lay out, and a Qwen-Omni model formats prompts through its processor's own template.

You can add your custom chat template by implementing the `ChatTemplate` class — or `MultimodalChatTemplate` if it needs the per-modality token counts. A `ChatTemplate` is built from a tokenizer; a `MultimodalChatTemplate` is built from the processor instead, since laying out placeholders also needs the grid parameters the processor used.
**Custom Template Implementation**:  
```python
from veomni.data.chat_template import ChatTemplate

class CustomTemplate(ChatTemplate):
    def encode_messages(self, messages: Sequence[Dict[str, str]], max_seq_len: int = 8192) -> Dict[str, List[int]]:
        # Implement encoding logic
        pass
```

`encode_messages` is the only method you have to write: training lays out tokens through it, including the assistant-only label mask that jinja cannot express. `get_jinja_template` is optional and read by nothing in the training or export path — an exported checkpoint keeps whatever chat template it shipped with, so selecting a template here never rewrites it.


## DataLoader
VeOmni offered a flexible and powerful dataloader implementation, which supports
- remove padding (packing) strategy
- dynamic batching strategy

(source code: [veomni/data/data_loader.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/data/data_loader.py)):

```python
from veomni.data import build_dataloader
train_dataloader = build_dataloader(
    dataloader_type=args.data.dataloader.type,
    dataset=train_dataset,
    micro_batch_size=args.train.micro_batch_size, # micro batch size
    global_batch_size=args.train.global_batch_size, # global batch size
    dataloader_batch_size=args.train.dataloader_batch_size, # dataloader batch size, how many micro batches to get with next(train_dataloader), automatically calculate
    max_seq_len=args.data.max_seq_len, # max sequence length
    train_steps=args.train_steps, # calculated by args.compute_train_steps
    dyn_bsz=args.train.dyn_bsz, # enable dynamic batching
    bsz_warmup_ratio=args.train.bsz_warmup_ratio, # bsz warmup ratio
    bsz_warmup_init_mbtoken=args.train.bsz_warmup_init_mbtoken, # bsz warmup init micro batch token
    dyn_bsz_buffer_size=args.data.dyn_bsz_buffer_size, # dynamic batching buffer size
    num_workers=args.data.dataloader.num_workers, # dataloader num workers
    drop_last=args.data.dataloader.drop_last,  # dataloader drop last
    pin_memory=args.data.dataloader.pin_memory,  # dataloader pin memory
    prefetch_factor=args.data.dataloader.prefetch_factor, # dataloader prefetch factor
    seed=args.train.seed, # random seed
    build_collate_fn=True,
    collate_fn_kwargs=collate_fn_kwargs, # kwargs for collate_fn
)
```

### Collate Function
VeOmni default supports a unified collate function for all tasks (text task, multimodal task, omni task, etc.) (source code: [veomni/data/data_collator.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/data/data_collator.py)). The `MainCollator` handles: packing sequences, precompute position_ids & cu_seqlens & max_seqlens, and sequence parallel slice.

Users can pass `collate_fn_kwargs` to control the behavior of the collate function.

1. DataCollateInfo
The `DataCollateInfo` is defined as:
- pack_dim: Dim to pack in batch. Default is 0. If -1, pack in last dim and unsqueeze(0)
> `input_ids` is -1, and `pixel_values` is 0.
- sp_slice: Whether to do sp slice when sp_enabled. Default is False.
> `input_ids` is true, and `image_mask` is false, as we need the full sequence of `image_mask` on each sp rank.
- sp_pad_value: sp_pad value of a sequence in batch. Not pad if None. Default is None.
> `labels` is -100, and `image_mask` is 0.
- sp_pad_scale: sp_pad scale of a sequence in batch. Default is 1.
> `pixel_values` is merge_size ** 2 for qwen-vl-series.
2. seq_classification
If seq_classification is True, the collate function will not shift and mask the labels during packing and sp_slice.
3. pad_to_length
If pad_to_length is True, the collate function will pad the desired sequences to the max_seq_len. Default is False. More details in [data_packing_and_dyn_bsz.md](./data_packing_and_dyn_bsz.md).

An example of usage in `def build_data_collate_info` in [veomni/trainer/vlm_trainer.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/vlm_trainer.py) for training qwen-omni-models.


## Model and Optimizer
### Model Initialization
`build_foundation_model` implement the model initialization with the config and weights path.
- meta device init
- init model from model config or weights path

- source code [veomni/models/auto.py](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/models/auto.py)

```python
from veomni.models import build_foundation_model

model = build_foundation_model(
    config_path=args.model.config_path, # model config path, can be None if weights_path is not None
    weights_path=args.model.model_path, # model weights path, can be None if config_path is not None
    init_device=args.model.accelerator.init_device, # model init device
    torch_dtype="float32" if args.model.accelerator.fsdp_config.mixed_precision.enable else "bfloat16",
    ops_implementation=args.model.ops_implementation,
    config_kwargs=config_kwargs,
)

# You can replace the following code if you want to use the AutoModelForCausalLM from transformers.
# model = AutoModelForCausalLM.from_pretrained(args.model.model_path)
```

### Parallelization your model
```python
from veomni.distributed.torch_parallelize import build_parallelize_model
model = build_parallelize_model(
    model,
    init_device=args.model.accelerator.init_device, # model init device
    weights_path=args.model.model_path,
    enable_reshard_after_forward=args.model.accelerator.fsdp_config.reshard_after_forward, # enable reshard after forward for FSDP2
    mixed_precision=args.model.accelerator.fsdp_config.mixed_precision, # enable mixed precision
    enable_gradient_checkpointing=args.model.accelerator.gradient_checkpointing.enable, # enable gradient checkpointing
    enable_fsdp_offload=args.model.accelerator.fsdp_config.offload, # enable fsdp offload
    basic_modules=list(set(getattr(model, "_no_split_modules", None) or []) | set(args.model.basic_modules)), # FSDP basic modules
    enable_reentrant=args.model.accelerator.gradient_checkpointing.enable_reentrant,
    early_stop=args.model.accelerator.gradient_checkpointing.early_stop,
    enable_forward_prefetch=args.model.accelerator.fsdp_config.forward_prefetch,
    broadcast_model_weights_from_rank0=args.model.broadcast_model_weights_from_rank0, # load model weights
    extra_parallel_stream_load=args.model.extra_parallel_stream_load,
    max_load_broadcast_size=args.model.accelerator.fsdp_config.max_load_broadcast_size, # max load broadcast size
    # Muon's zero-comm expert layout is decided here, not by build_optimizer.
    muon_expert_zero_comm=args.model.optimizer.type == "muon" and args.model.optimizer.muon_expert_zero_comm,
)
```

### Optimizer and LR Scheduler

`build_optimizer` supports four optimizer types via `model.optimizer.type`:

| Type | Description |
|------|-------------|
| `adamw` (default) | Standard `torch.optim.AdamW`. |
| `adafactor` | `DistributedAdafactor`: Hugging Face Adafactor whose factored row/column statistics keep their FSDP2 DTensor placement. Fixed `lr` (no relative step), `beta1=None`, `decay_rate=-0.8`, `clip_threshold=1.0`; `betas` and `eps` are ignored. Works with FSDP2 and FSDP2 + ExtraParallel (incompatible with `fsdp_mode: hyper_fsdp2`, `fsdp_config.offload: true`, and `state_offload: cpu`). For 2D non-persistent ExtraParallel parameters whose stripped ExtraParallel shard dimension is in the last two dims, Adafactor falls back to unfactored `exp_avg_sq` to preserve EP/DCP placement consistency (resuming between `para_size=1` and `para_size>1` resets state on those 2D parameters). |
| `anyprecision_adamw` | Mixed-precision AdamW (Llama-recipes' AnyPrecisionAdamW). |
| `muon` | [Muon](https://kellerjordan.github.io/posts/muon/) (PyTorch 2.9+) for 2D hidden weights and 3D MoE expert stacks (Phase 2), with AdamW for embeddings, lm_head, biases, norms, and 2D matrices that route, mix or gate rather than transform features (MoE router gates, mHC stream mixing, the DSA indexer's `weights_proj`, compressor `gate_proj`) — see `_DEFAULT_ADAMW_NAME_PATTERNS` in `veomni/optim/muon.py`. Returns a `MultiOptimizer` wrapping both. Supports single-device, FSDP2 (dense models), and FSDP2 + ExtraParallel (EP) for MoE. |

`model.optimizer.state_offload: cpu` (supported for `type: adamw` and `type: muon`)
keeps the moment states in host buffers — pinned by default, pageable when
`state_offload_pin_memory` is `false` or a pinned allocation fails — lowering
peak device memory, with a different shape per algorithm:

* `adamw` streams its two moments to the device in batches sized from the
  currently free device memory.
* `muon` holds one `momentum_buffer` per parameter, which no other tensor reads,
  so it streams that buffer in immediately before each parameter's update and
  writes it back straight after. Non-all-to-all parameters (single-device and
  3D local expert stacks under `muon_expert_zero_comm`) stage one local shard at
  a time; FSDP2-sharded 2D parameters entering the owner-assigned all-to-all
  path keep up to one chunk of `shard_world_size` local update shards live until
  the chunk flushes (still bounded by roughly one full parameter instead of the
  entire Muon group). Under `type: muon` the AdamW sibling group (embeddings,
  `lm_head`, norms) offloads in batches too via `SwapAdamW`.

Muon-specific hyperparameters live under `model.optimizer.muon_*` (e.g. `muon_lr`, `muon_momentum`, `muon_adjust_lr_fn`); `lr` / `weight_decay` / `betas` continue to drive the AdamW sibling group.

Muon-specific knobs (only consulted when `optimizer.type == "muon"`):

| Field | Default | Description |
|-------|---------|-------------|
| `muon_lr` | `None` | Learning rate for the Muon group. Unset: inherits `optimizer.lr` when `muon_adjust_lr_fn=match_rms_adamw` (default); uses `25×optimizer.lr` when `original` (Moonlight-style). |
| `muon_momentum` | `0.95` | Momentum factor (Nesterov when `muon_nesterov=True`). |
| `muon_nesterov` | `true` | Use Nesterov momentum. |
| `muon_weight_decay` | `0.0` | Decoupled weight decay for the Muon group. |
| `muon_ns_steps` | `5` | Number of Newton-Schulz iterations. |
| `muon_ns_coefficients` | `[3.4445, -4.7750, 2.0315]` | Quintic NS polynomial coefficients (a, b, c). |
| `muon_eps` | `1e-7` | Numerical-stability epsilon for the spectral-norm normalization. |
| `muon_adjust_lr_fn` | `match_rms_adamw` | Per-matrix LR adjustment. `original` follows Keller Jordan; `match_rms_adamw` matches the RMS of an AdamW update so AdamW-tuned hyperparams transfer. |
| `muon_expert_zero_comm` | `false` | **MoE / FSDP+EP only.** When `true`, expert FSDP shards along dim-0 (whole experts per rank) instead of the default dim-1 (hidden split), letting Muon's batched Newton-Schulz run with **zero communication**. Requires the model's ExtraParallel plan to declare a 3D expert stack sliced on dim 0, and every parameter it covers (2D per-expert biases included) to satisfy `(num_experts / ep_size) % ep_fsdp_size == 0`; otherwise the trainer logs a warning and falls back to the dim-1 + all-to-all-gather path. Non-expert ExtraParallels such as `emb` keep their default layout. |
| `muon_ns_implementation` | `gram_quack` | Newton–Schulz backend: `std`, `gram` (pure PyTorch Gram-NS), or `gram_quack` (default; Dao-AILab + quack CuTeDSL GEMM; falls back to `gram` with a warning if unavailable). |
| `muon_gram_ns_reset_iterations` | `[2]` | Restart indices for Gram-NS (`gram` / `gram_quack` only). |
| `muon_head_group_size` | `0` | Attention heads per orthogonalization block ("Muon Split", see below). `0` keeps one polar factor per projection, `1` is fully per-head, `g>1` groups `g` heads per block. Any value `>= 1` also requires `muon_head_split_modules`. |
| `muon_head_split_modules` | `[]` | Projections to head-split, each matched as a leaf module name or a dotted path suffix (`self_attn.q_b_proj`). **Required** when `muon_head_group_size >= 1`; there is no default list. See below for the nested-name rule. |

On build, VeOmni logs a one-line `[Muon]` summary (NS backend, resolved LRs, `expert_zero_comm`). Whether zero-comm sharding actually activated is logged separately as `[muon_expert_zero_comm]` during parallelize.

### Head-split Muon (`muon_head_group_size`)

Attention computes scores per head, but Muon's natural unit is the whole matrix.
Setting `muon_head_group_size` splits a head-stacked projection into row blocks
and gives each block its own polar factor — GLM-5's "Muon Split".

Both knobs are needed to turn it on; there is no built-in module list, because a
default would quietly change the update math for every model whose attention uses
the same names:

```yaml
model:
  optimizer:
    type: muon
    muon_head_group_size: 1            # heads per block
    muon_head_split_modules: [self_attn.q_b_proj]  # which projections to split
```

Whether this helps depends on the shape of the stacked matrix:

- **Wide or square** (`num_heads * head_dim <= in_features`, e.g. classic MHA
  `q_proj`, GQA `k_proj`/`v_proj`): full-matrix orthogonalization already makes
  every head block a partial isometry, so splitting only drops the cross-head
  orthogonality constraint. Expect a wash; Tri Dao's Gram-NS report measured
  *higher* loss when splitting near-square Llama attention weights by head.
- **Much taller than wide** (`num_heads * head_dim >> in_features`, e.g. MLA /
  low-rank up-projections such as DeepSeek V4's `q_b_proj` at `[32768, 1024]`):
  the full matrix's polar factor is capped at `rank <= in_features`, so all heads
  share one small update budget and weak-gradient heads are starved. Splitting
  restores a full-scale whitened update per head. This is the case where GLM-5
  reported MLA catching up to GQA-8, with stable attention logits and no QK-Clip.

Intermediate group sizes often beat both extremes (the current modded-nanoGPT
record orthogonalizes Q/K in head *pairs*), so `g` is a tunable, not a switch.

Mechanics worth knowing when running an A/B:

- The LR adjustment (`muon_adjust_lr_fn`) is computed from the **block** shape,
  not the full matrix. Without that, a split `[32768, 1024]` param would take a
  `sqrt(32)`-times-larger step and the experiment would really be measuring a
  learning-rate change.
- Splitting is applied by name, so pick the list deliberately. Reasonable
  starting points: `[self_attn.q_b_proj]` for DeepSeek V3/V4 MLA up-projections,
  `[q_proj, k_proj, v_proj]` for GQA attention, `[wq_b]` for a GLM MoE DSA
  indexer. Nothing stops you from listing `o_proj` (head-structured along
  *columns*) or MLA `kv_b_proj` (interleaves K and V inside each head), but row
  blocks would not line up with heads there.
- Each entry matches a leaf module name **or any dotted path suffix**, so
  `q_b_proj`, `self_attn.q_b_proj` and `compressor.indexer.q_b_proj` all address
  the projections they name. That is how DeepSeek-V4 is disambiguated: its DSA
  indexer, which sits *inside* the MLA under the compressor, names its own
  up-projection `q_b_proj` too, so a bare `[q_b_proj]` would head-split the MLA's
  8 heads and the indexer's `[index_n_heads * index_head_dim, q_lora_rank]` stack
  at once. Rather than pick one, VeOmni rejects the entry and names the two
  qualified forms:

  ```
  muon_head_split_modules entry 'q_b_proj' is ambiguous: it selects
  model.layers.3.self_attn.q_b_proj (8 heads) and
  model.layers.3.self_attn.compressor.indexer.q_b_proj (64 heads), and the second
  sits inside the module holding the first, so the name cannot say which one was
  meant. Replace it with 'self_attn.q_b_proj' or 'indexer.q_b_proj' -- list both
  to split both.
  ```

  Note **replace**, not supplement: `[q_b_proj, self_attn.q_b_proj]` is refused
  too, because the bare entry still selects both sites. The rule is per pair of
  selected projections rather than per entry, so there is no spelling that slips
  a nested pair through, and it holds at every `muon_head_group_size` — including
  the sizes where one side of the pair stops splitting on its own.

  Only *nested* matches are rejected. Sibling matches stay selected together,
  because there the plain reading is unambiguous: Qwen2.5-Omni's text and audio
  towers both name a `q_proj`, neither encloses the other, and `[q_proj]` means
  both. GLM MoE DSA needs nothing special either — its indexer calls its
  up-projection `wq_b` while the attention around it uses `q_b_proj`, so the two
  names never collide.

  **Migration.** `muon_head_split_modules: [q_b_proj]` was previously accepted on
  DeepSeek-V4 and quietly split the indexer along with the MLA; it now fails at
  optimizer construction. Use `[self_attn.q_b_proj]` for the MLA alone, or add
  `indexer.q_b_proj` to keep splitting both. Every other model in the repo is
  unaffected — no other pair of head-declaring modules shares a child name
  through nesting.
- The head count is never guessed from the shape alone: a projection is split
  only when its row count equals a *declared* head count times a *declared*
  per-head dim (`num_heads`/`n_heads`/config equivalents against
  `head_dim`/`qk_head_dim`, module attributes before config). MLA sets
  `config.head_dim` to the rope part only, so `rows // head_dim` would cut each
  head into pieces. Anything that cannot be resolved is skipped with a warning.
- Params are grouped by block count into separate Muon param groups. With the
  option off, the optimizer state dict is unchanged, so existing checkpoints
  resume as before. Turning it on adds one `head_blocks` entry per split param;
  VeOmni's DCP loader tolerates its absence in an older checkpoint, and the
  configured value always wins over a stored one.
- Blocks are smaller matrices, so Newton–Schulz gets cheaper — the aspect ratio
  seen by Gram-NS drops by roughly the number of blocks.

For MoE training under FSDP2+EP, the Muon flow auto-classifies each parameter into one of four code paths in `DistributedMuon`:

| Param layout | Path | Comm at Muon time |
|--------------|------|-------------------|
| plain `Tensor` / replicated `DTensor` | `local` | none |
| 2D `DTensor` with `Shard(0)` | `fsdp_gather_2d` | one all-to-all over the shard mesh; under HSDP the replicated dims are skipped, so only the shard dim communicates |
| 2D `DTensor` with any other `Shard` layout | `fsdp_gather_2d` | one all-gather over the FSDP mesh |
| 3D `DTensor` with `Shard(0)` (zero-comm backend) | `moe_local_3d` | none — batched NS runs on `_local_tensor` |
| 3D `DTensor` with `Shard(d>0)` (default backend) | `moe_gather_3d` | one all-to-all-gather over the `ep_fsdp` mesh |

See `configs/text/qwen3_moe_muon.yaml` for an end-to-end Qwen3-MoE-30B-A3B sample.

```python
from veomni.optim import build_lr_scheduler, build_optimizer

optimizer = build_optimizer(
    model,
    lr=args.model.optimizer.lr,
    betas=args.model.optimizer.betas,
    weight_decay=args.model.optimizer.weight_decay,
    optimizer_type=args.model.optimizer.type,
    # Hand over the config so optimizer-specific knobs (the muon_* fields) are
    # read here instead of being unpacked by each trainer. The one exception is
    # muon_expert_zero_comm, which picks an FSDP shard layout and so has to be
    # passed to build_parallelize_model above.
    optimizer_config=args.model.optimizer,
    # ... other parameters
)

lr_scheduler = build_lr_scheduler(
    optimizer,
    train_steps=args.train_steps * args.train.num_train_epochs,
    # ... other parameters
)
```


## Train Loop
After the parallel_state, model, optimizer, and dataloader are initialized, you can start the training loop. The supported path is [`BaseTrainer`](./trainer.md), which owns this loop and reads optimizer / clip / preprocessor off `trainer.model` (`VeOmniModelRuntime`). The snippet below is the same shape, written out by hand:

```python
for epoch in range(args.train.num_train_epochs):
    data_iterator = iter(train_dataloader)
    for _ in range(args.train_steps):
        micro_batches = next(data_iterator)
        for micro_batch in micro_batches:
            loss = model(**micro_batch).loss / len(micro_batches)
            loss.backward()

        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
```


### Custom Loss Function
```python
import torch

loss_fct = torch.nn.CrossEntropyLoss()

def loss_func(logits, labels):
    return loss_fct(logits, labels)

# In train loop:
output = model(**micro_batch)
logits = output.logits
loss = loss_func(logits, labels) / len(micro_batches)
```
