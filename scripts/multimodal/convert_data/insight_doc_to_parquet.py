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

"""Convert ``m-Just/InSight-doc-SFT-18k`` rows into SeedOmni OpenAI tool-use parquet shards.

Raw ``InSight-doc-SFT-18k`` rows store Qwen-style inline ``<tool_call>...</tool_call>``
JSON blocks inside assistant message strings and ``<image>`` placeholders inside
user/tool text. This script converts each row into the model-agnostic SeedOmni
multimodal tool-use parquet schema consumed by ``multimodal_tool_sft``:

* ``source_name`` (string): ``"multimodal_tool_sft"`` (configurable via ``--source_name``).
* ``conversations`` (JSON bytes): standard OpenAI message list:
  - ``system`` carries ``tools`` (OpenAI function schemas).
  - ``user`` and ``tool`` carry structured content lists ``[{"type": "text", "text": ...}, {"type": "image"}, ...]``.
  - ``assistant`` carries structured ``tool_calls`` (and optional ``reasoning_content`` if ``<think>...</think>`` appears).
  - Each ``tool`` message is tagged with the matching ``tool_call_id``.
* ``images`` (list<binary>): raw PNG/JPEG image bytes paired positionally with every
  ``{"type": "image"}`` block across ``user`` and ``tool`` turns.
* ``id`` (string), ``data_source`` (string), ``num_tool_calls`` (int64): source metadata.

Usage::

    # Convert local parquet shard(s)
    python scripts/multimodal/convert_data/insight_doc_to_parquet.py \\
        --inputs '/abs/path/to/InSight-doc-SFT-18k/data/*.parquet' \\
        --output_dir /abs/path/to/insight_doc_sft

    # Pull a small demo slice directly from Hugging Face via HTTP Range requests
    python scripts/multimodal/convert_data/insight_doc_to_parquet.py \\
        --hf_repo m-Just/InSight-doc-SFT-18k \\
        --hf_file data/train-000000.parquet \\
        --row_groups 0,9,10,12,15,17,18,20,23,27,31,33,35,39,40,42 \\
        --output_dir /abs/path/to/insight_doc_sft_demo
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_IMAGE_TAG = "<image>"

OUTPUT_SCHEMA = pa.schema(
    [
        ("source_name", pa.string()),
        ("conversations", pa.binary()),
        ("images", pa.list_(pa.binary())),
        ("id", pa.string()),
        ("data_source", pa.string()),
        ("num_tool_calls", pa.int64()),
    ]
)


def split_image_content(text: str) -> list[dict[str, Any]]:
    """Split raw ``<image>``-tagged text into OpenAI multimodal content blocks."""
    if _IMAGE_TAG not in text:
        return [{"type": "text", "text": text}]
    blocks: list[dict[str, Any]] = []
    segments = text.split(_IMAGE_TAG)
    for idx, seg in enumerate(segments):
        cleaned = seg.strip("\n")
        if cleaned:
            blocks.append({"type": "text", "text": cleaned})
        if idx < len(segments) - 1:
            blocks.append({"type": "image"})
    return blocks


def parse_assistant_message(raw_content: str, call_counter: int) -> tuple[dict[str, Any], list[str], int]:
    """Extract optional ``<think>`` and inline ``<tool_call>`` blocks into an OpenAI assistant dict."""
    text = raw_content
    reasoning_content: str | None = None
    think_match = _THINK_RE.search(text)
    if think_match:
        reasoning_content = think_match.group(1).strip()
        text = _THINK_RE.sub("", text, count=1)

    tool_calls: list[dict[str, Any]] = []
    call_ids: list[str] = []
    for match in _TOOL_CALL_RE.finditer(text):
        payload = json.loads(match.group(1))
        name = payload["name"]
        arguments = payload.get("arguments", {})
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        call_id = f"call_{call_counter}"
        call_counter += 1
        call_ids.append(call_id)
        tool_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )

    clean_content = _TOOL_CALL_RE.sub("", text).strip()
    msg: dict[str, Any] = {"role": "assistant", "content": clean_content}
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg, call_ids, call_counter


def _extract_image_bytes(raw_images: list[Any]) -> list[bytes]:
    out: list[bytes] = []
    for img in raw_images or []:
        if isinstance(img, dict):
            data = img.get("bytes")
            if data is None and img.get("path"):
                data = Path(img["path"]).read_bytes()
        elif isinstance(img, (bytes, bytearray, memoryview)):
            data = bytes(img)
        else:
            raise TypeError(f"Unsupported image entry type: {type(img).__name__}")
        if not data:
            raise ValueError("Empty image payload in InSight-doc row")
        out.append(bytes(data))
    return out


def convert_row(row: dict[str, Any], *, source_name: str = "multimodal_tool_sft") -> dict[str, Any]:
    """Convert one raw InSight-doc-SFT-18k row into the SeedOmni OpenAI tool-use row schema."""
    raw_messages = row["messages"]
    raw_tools = row.get("tools") or []
    image_bytes = _extract_image_bytes(row.get("images") or [])

    conversations: list[dict[str, Any]] = []
    pending_call_ids: list[str] = []
    call_counter = 0
    image_placeholders = 0
    tools_attached = False

    for raw_msg in raw_messages:
        role = raw_msg["role"]
        content = str(raw_msg.get("content") or "")

        if role == "system":
            msg: dict[str, Any] = {"role": "system", "content": content}
            if raw_tools and not tools_attached:
                msg["tools"] = raw_tools
                tools_attached = True
            conversations.append(msg)
        elif role == "user":
            if raw_tools and not tools_attached:
                conversations.append({"role": "system", "content": "", "tools": raw_tools})
                tools_attached = True
            blocks = split_image_content(content)
            image_placeholders += sum(1 for b in blocks if b["type"] == "image")
            conversations.append({"role": "user", "content": blocks})
        elif role == "assistant":
            msg, new_call_ids, call_counter = parse_assistant_message(content, call_counter)
            pending_call_ids = list(new_call_ids)
            conversations.append(msg)
        elif role == "tool":
            blocks = split_image_content(content)
            image_placeholders += sum(1 for b in blocks if b["type"] == "image")
            tool_msg: dict[str, Any] = {"role": "tool", "content": blocks}
            if pending_call_ids:
                tool_msg["tool_call_id"] = pending_call_ids.pop(0)
            conversations.append(tool_msg)
        else:
            raise ValueError(f"Unsupported role {role!r} in row {row.get('id')!r}")

    if image_placeholders != len(image_bytes):
        raise ValueError(
            f"Row {row.get('id')!r}: found {image_placeholders} <image> placeholder(s) "
            f"but {len(image_bytes)} image(s) in images column."
        )

    return {
        "source_name": source_name,
        "conversations": json.dumps(conversations, ensure_ascii=False).encode("utf-8"),
        "images": image_bytes,
        "id": str(row.get("id") or ""),
        "data_source": str(row.get("data_source") or ""),
        "num_tool_calls": int(row.get("num_tool_calls") or 0),
    }


class _RequestsRangeFile(io.RawIOBase):
    """Minimal seekable HTTP Range reader backed by ``requests`` (honors proxy env vars)."""

    def __init__(self, url: str, *, size: int | None = None, final_url: str | None = None) -> None:
        import requests

        self.session = requests.Session()
        if size is None or final_url is None:
            for attempt in range(5):
                try:
                    resp = self.session.head(url, allow_redirects=True, timeout=30)
                    resp.raise_for_status()
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(1.0 * (attempt + 1))
            self.size = int(resp.headers["Content-Length"])
            self.final_url = resp.url
        else:
            self.size = size
            self.final_url = final_url
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        for attempt in range(5):
            try:
                resp = self.session.get(self.final_url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                resp.raise_for_status()
                data = resp.content
                self.pos += len(data)
                return data
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError("Unreachable")

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def _iter_local_rows(pattern: str, max_samples: int | None) -> list[dict[str, Any]]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No parquet files matched {pattern!r}")
    rows: list[dict[str, Any]] = []
    for path in paths:
        table = pq.read_table(path)
        for item in table.to_pylist():
            rows.append(item)
            if max_samples is not None and len(rows) >= max_samples:
                return rows
    return rows


def _iter_hf_range_rows(
    hf_repo: str,
    hf_file: str,
    row_groups: list[int] | None,
    max_samples: int | None,
    workers: int,
) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{hf_file}"
    probe = _RequestsRangeFile(url)
    pf0 = pq.ParquetFile(probe)
    total_rgs = pf0.num_row_groups
    selected = list(range(total_rgs)) if row_groups is None else row_groups
    if max_samples is not None:
        selected = selected[:max_samples]

    def _read_one(rg_idx: int) -> tuple[int, list[dict[str, Any]]]:
        rf = _RequestsRangeFile(url, size=probe.size, final_url=probe.final_url)
        pf = pq.ParquetFile(rf)
        return rg_idx, pf.read_row_group(rg_idx).to_pylist()

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for _, batch in sorted(pool.map(_read_one, selected), key=lambda x: x[0]):
            rows.extend(batch)
            if max_samples is not None and len(rows) >= max_samples:
                return rows[:max_samples]
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=str, default=None, help="Local glob pattern for raw InSight-doc parquets.")
    parser.add_argument(
        "--hf_repo",
        type=str,
        default="m-Just/InSight-doc-SFT-18k",
        help="Hugging Face dataset repo (used when --inputs is omitted).",
    )
    parser.add_argument(
        "--hf_file",
        type=str,
        default="data/train-000000.parquet",
        help="Parquet file path inside --hf_repo.",
    )
    parser.add_argument(
        "--row_groups",
        type=str,
        default=None,
        help="Comma-separated row-group indices to fetch from --hf_file (e.g. '0,9,10,20').",
    )
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap on total rows written.")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent HTTP Range workers for HF downloads.")
    parser.add_argument("--source_name", type=str, default="multimodal_tool_sft", help="SeedOmni preprocessor key.")
    parser.add_argument("--rows_per_shard", type=int, default=1000, help="Max rows per output parquet shard.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for converted parquet shards.")
    return parser.parse_args()


def write_shards(converted: list[dict[str, Any]], out_dir: Path, rows_per_shard: int) -> list[Path]:
    """Write converted rows to ``out_dir`` via a staging dir, refusing existing parquet shards."""
    if rows_per_shard <= 0:
        raise ValueError(f"rows_per_shard must be positive, got {rows_per_shard!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.rglob("*.parquet"))
    if existing:
        raise FileExistsError(
            f"Output directory {out_dir} already contains {len(existing)} parquet shard(s) "
            f"(e.g. {existing[0].relative_to(out_dir)}); remove or use an empty directory to avoid mixing stale shards."
        )

    staging_dir = Path(tempfile.mkdtemp(prefix=".staging-", dir=out_dir))
    written: list[Path] = []
    try:
        staged: list[tuple[Path, Path]] = []
        for shard_idx, start in enumerate(range(0, len(converted), rows_per_shard)):
            chunk = converted[start : start + rows_per_shard]
            table = pa.Table.from_pylist(chunk, schema=OUTPUT_SCHEMA)
            filename = f"train-{shard_idx:05d}.parquet"
            staged_path = staging_dir / filename
            pq.write_table(table, staged_path)
            staged.append((staged_path, out_dir / filename))

        for staged_path, final_path in staged:
            os.replace(staged_path, final_path)
            written.append(final_path)
            print(f"Wrote {final_path.name} -> {final_path} ({final_path.stat().st_size / 1e6:.2f} MB)")
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
    return written


def main() -> None:
    args = parse_args()
    if args.inputs:
        raw_rows = _iter_local_rows(args.inputs, args.max_samples)
    else:
        rg_indices = [int(x.strip()) for x in args.row_groups.split(",") if x.strip()] if args.row_groups else None
        raw_rows = _iter_hf_range_rows(args.hf_repo, args.hf_file, rg_indices, args.max_samples, args.workers)

    converted = [convert_row(r, source_name=args.source_name) for r in raw_rows]
    write_shards(converted, Path(args.output_dir), args.rows_per_shard)

    total_imgs = sum(len(r["images"]) for r in converted)
    total_calls = sum(r["num_tool_calls"] for r in converted)
    print(f"Done: {len(converted)} rows, {total_imgs} images, {total_calls} tool calls.")


if __name__ == "__main__":
    main()
