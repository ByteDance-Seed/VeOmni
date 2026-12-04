"""Export LeRobot v3.0 episodes for VeOmni's Parquet loader."""

import argparse
from io import BytesIO
from itertools import groupby, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torchvision.transforms.functional import to_pil_image


def _validate_rgb_camera(key: str, feature: dict) -> None:
    shape = feature["shape"]
    names = feature.get("names") or ()
    info = feature.get("info") or {}
    channel_first = names[0] in ("channel", "channels") if names else len(shape) == 3 and shape[0] == 3
    channel_axis = 0 if channel_first else -1
    is_depth = info.get("video.is_depth_map") or info.get("is_depth_map")
    if len(shape) != 3 or shape[channel_axis] != 3 or info.get("video.channels", 3) != 3 or is_depth:
        raise ValueError(
            f"Camera {key!r} has unsupported metadata (shape={tuple(shape)}, depth={bool(is_depth)}). "
            "The exporter supports only three-channel RGB cameras."
        )


def _encode_camera(key: str, frame: torch.Tensor) -> bytes:
    if frame.ndim != 3 or frame.shape[0] != 3:
        raise ValueError(
            f"Camera {key!r} returned shape {tuple(frame.shape)}. The exporter supports only three-channel RGB cameras."
        )
    if frame.is_floating_point():
        frame = frame.mul(255).round().to(torch.uint8)
    with BytesIO() as buffer:
        to_pil_image(frame).save(buffer, format="PNG")
        return buffer.getvalue()


def _export_features(dataset):
    if not len(dataset):
        raise ValueError("No frames found in the selected episodes.")

    features = dataset.meta.features
    camera_keys = dataset.meta.camera_keys
    required_vectors = ("observation.state", "action")
    missing_features = set(required_vectors) - features.keys()
    if missing_features:
        raise ValueError(f"Missing required features: {sorted(missing_features)}.")
    if not camera_keys:
        raise ValueError("Expected at least one three-channel RGB camera.")
    for key in camera_keys:
        _validate_rgb_camera(key, features[key])

    scalar_fields = [
        ("index", pa.int64()),
        ("episode_index", pa.int64()),
        ("frame_index", pa.int64()),
        ("timestamp", pa.float32()),
    ]
    reserved_keys = {key for key, _ in scalar_fields} | set(required_vectors)
    extra_vectors = tuple(
        key
        for key, feature in features.items()
        if key not in reserved_keys and feature["dtype"] == "float32" and len(feature["shape"]) == 1
    )
    return scalar_fields, required_vectors, extra_vectors, camera_keys


def _write_parquet(output_path, schema, batches):
    if output_path.suffix != ".parquet":
        raise ValueError("Output path must end in .parquet.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete file so the loader cannot pick up a partial export.
    with TemporaryDirectory(dir=output_path.parent, prefix=".lerobot-") as tmp_dir:
        tmp_path = Path(tmp_dir) / output_path.name
        with pq.ParquetWriter(tmp_path, schema) as writer:
            for batch in batches:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        tmp_path.replace(output_path)


def export_lerobot_dataset(dataset, output_path: Path) -> None:
    """Write one row per frame, keeping camera and action data at the same index."""
    scalar_fields, required_vectors, extra_vectors, camera_keys = _export_features(dataset)
    vector_keys = (*required_vectors, *extra_vectors)
    vector_fields = [(key, pa.list_(pa.float32())) for key in vector_keys]
    camera_fields = [(key, pa.binary()) for key in camera_keys]
    schema = pa.schema([("task", pa.string()), *scalar_fields, *vector_fields, *camera_fields])

    def rows():
        for index in range(len(dataset)):
            sample = dataset[index]
            row = {key: sample[key].tolist() for key, _ in scalar_fields}
            # LeRobot returns features of shape (1,) as scalar tensors.
            row.update({key: torch.atleast_1d(sample[key]).tolist() for key in vector_keys})
            row["task"] = sample["task"]
            row.update({key: _encode_camera(key, sample[key]) for key in camera_keys})
            yield row

    frames = rows()
    _write_parquet(output_path, schema, iter(lambda: list(islice(frames, 64)), []))


def export_lerobot_episodes(dataset, output_path: Path) -> None:
    """Write one row per episode with aligned sequences and references to source videos."""
    scalar_fields, required_vectors, extra_vectors, camera_keys = _export_features(dataset)
    video_keys = [key for key in camera_keys if dataset.meta.features[key]["dtype"] == "video"]
    image_keys = [key for key in camera_keys if dataset.meta.features[key]["dtype"] == "image"]
    timeline_fields = [(key, pa.list_(dtype)) for key, dtype in scalar_fields if key != "episode_index"]
    vector_type = pa.list_(pa.list_(pa.float32()))
    fields = [
        ("episode_index", pa.int64()),
        ("fps", pa.float64()),
        ("tasks", pa.list_(pa.string())),
        ("task_index", pa.list_(pa.int64())),
        *timeline_fields,
        ("state", vector_type),
        ("action", vector_type),
        ("video_keys", pa.list_(pa.string())),
        ("videos", pa.list_(pa.string())),
        ("video_from_timestamps", pa.list_(pa.float64())),
        ("video_to_timestamps", pa.list_(pa.float64())),
    ]
    if extra_vectors:
        fields.append(("observations", pa.struct([(key, vector_type) for key in extra_vectors])))
    if image_keys:
        fields.append(("images", pa.struct([(key, pa.list_(pa.binary())) for key in image_keys])))

    # Access LeRobot's already-filtered records without decoding video frames.
    raw_fields = [key for key, _ in scalar_fields] + ["task_index", *required_vectors, *extra_vectors, *image_keys]
    records = dataset.hf_dataset.select_columns(raw_fields)

    def episodes():
        for episode_index, frames in groupby(records, key=lambda record: record["episode_index"].item()):
            metadata = dataset.meta.episodes[episode_index]
            task_indices = {}
            row = {key: [] for key, _ in timeline_fields}
            row.update(
                episode_index=episode_index,
                fps=dataset.meta.fps,
                task_index=[],
                state=[],
                action=[],
                video_keys=video_keys,
                videos=[],
                video_from_timestamps=[],
                video_to_timestamps=[],
            )
            for key in video_keys:
                path = dataset.root / dataset.meta.get_video_file_path(episode_index, key)
                if not path.is_file():
                    raise FileNotFoundError(path)
                row["videos"].append(path.relative_to(dataset.root).as_posix())
                row["video_from_timestamps"].append(metadata[f"videos/{key}/from_timestamp"])
                row["video_to_timestamps"].append(metadata[f"videos/{key}/to_timestamp"])
            if extra_vectors:
                row["observations"] = {key: [] for key in extra_vectors}
            if image_keys:
                row["images"] = {key: [] for key in image_keys}
            for frame_number, sample in enumerate(frames):
                if sample["frame_index"].item() != frame_number:
                    raise ValueError(f"Episode {episode_index} has missing or out-of-order frames.")
                for key, _ in timeline_fields:
                    row[key].append(sample[key].item())
                task_index = sample["task_index"].item()
                row["task_index"].append(task_indices.setdefault(task_index, len(task_indices)))
                row["state"].append(torch.atleast_1d(sample["observation.state"]).tolist())
                row["action"].append(torch.atleast_1d(sample["action"]).tolist())
                for key in extra_vectors:
                    row["observations"][key].append(torch.atleast_1d(sample[key]).tolist())
                for key in image_keys:
                    row["images"][key].append(_encode_camera(key, sample[key]))
            if len(row["index"]) != metadata["length"]:
                raise ValueError(f"Episode {episode_index} is incomplete.")
            row["tasks"] = [dataset.meta.tasks.iloc[index].name for index in task_indices]
            yield [row]

    _write_parquet(output_path, pa.schema(fields), episodes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="LeRobot dataset ID on the Hugging Face Hub.")
    parser.add_argument("--root", type=Path, help="Path to an existing local LeRobot dataset.")
    parser.add_argument("--revision", help="Hub tag, branch, or commit to use when downloading missing files.")
    parser.add_argument("--episodes", nargs="+", type=int, help="Episode indices to export. Defaults to all episodes.")
    parser.add_argument(
        "--layout", choices=("episode", "frame"), default="episode", help="Sample granularity. Defaults to episode."
    )
    parser.add_argument("--output", required=True, type=Path, help="Destination .parquet file.")
    args = parser.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        args.repo_id, root=args.root, revision=args.revision, episodes=args.episodes, video_backend="pyav"
    )
    export = export_lerobot_episodes if args.layout == "episode" else export_lerobot_dataset
    export(dataset, args.output)


if __name__ == "__main__":
    main()
