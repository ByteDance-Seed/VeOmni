#!/usr/bin/env python3
"""Shard a BridgeData V2 manifest in NVIDIA's SFT format without copying videos."""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.json as paj
import pyarrow.parquet as pq


def convert(local_dir: Path, num_shards: int = 16) -> None:
    """Keep the original row order and paths relative to sft_dataset_bridge/train."""
    if num_shards < 1:
        raise ValueError("num_shards must be positive.")
    train = local_dir / "sft_dataset_bridge" / "train"
    output = local_dir / "seedomni"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty. Choose a fresh dataset directory.")

    table = paj.read_json(train / "video_dataset_file.jsonl")
    if not len(table):
        raise ValueError("The BridgeData train manifest is empty.")
    for path in table["vision_path"].to_pylist():
        if not (train / path).is_file():
            raise FileNotFoundError(train / path)

    table = table.append_column("source_name", pa.repeat("cosmos3_bridge_data_v2", len(table)))
    output.mkdir(exist_ok=True)
    count = min(num_shards, len(table))
    for index in range(count):
        start = index * len(table) // count
        end = (index + 1) * len(table) // count
        pq.write_table(table.slice(start, end - start), output / f"shard-{index:05d}.parquet", compression="zstd")
    print(f"Wrote {len(table)} clips in {count} shards under {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local_dir", type=Path, required=True, help="Dataset root containing sft_dataset_bridge/train."
    )
    parser.add_argument("--num_shards", type=int, default=16)
    args = parser.parse_args()
    convert(args.local_dir, args.num_shards)
