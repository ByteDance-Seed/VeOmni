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

# ruff: noqa: F821
# Reason: This module patches PyTorch internal functions using types.FunctionType
# with __globals__ bound to the target module. Variables like DATA_OFFSETS_KEY,
# _write_sub_tensor_to_file_optimized, etc. are resolved at runtime from torch.distributed.checkpoint.

"""Patches for PyTorch DCP (Distributed Checkpoint) safetensors consolidation.

This module provides monkey patches for:
- Distributed file systems (e.g., HDFS via FUSE) that do not support r+b
  (read-write binary) file mode for random write access.
- Bounded-memory chunked streaming when consolidating contiguous dim-0
  whole-row shards, avoiding full-tensor host ``bytearray`` allocations.
- Integer and boolean tensors, whose byte sizes PyTorch's consolidator computes
  with ``torch.finfo`` even though it only accepts floating-point dtypes.
"""

import hashlib
import inspect
import types


_dcp_consolidation_patch_applied = False

# Fixed torch versions for this patch - update when upgrading torch
_SUPPORTED_TORCH_VERSION_PREFIXES = ("2.9", "2.10", "2.11", "2.12")
_EXPECTED_PROCESS_OUTPUT_FILE_ARGS = ("output_file", "output_data", "input_files_data")
_EXPECTED_PARSE_INPUT_METADATA_ARGS = ("input_files_data", "output_files_data")
_SUPPORTED_PROCESS_OUTPUT_FILE_SHA256 = {
    # torch 2.9.1
    "0837813477b4ca319890ef671b954f83bbe966f21a751875606b74e4e8e30ea8",
    # torch 2.10.0
    "794961d5aab4bcc419b08e9a41fbb4c80cb70ff19b07847c96f00cc193cee3a2",
    # torch 2.11.0 upstream source
    "ff25a85cc52018707334f1206760fe186146771e5357388f0b4d6bc19bdf61c1",
    # torch 2.11.0+cu130 CI wheel
    "433c9d026092f48f5ba02631975294de1a8ae98e020d5cb6ffd0f5db760476fe",
    # torch 2.12.0 / 2.12.1 (handle-based _read_tensor_data upstream; our patch uses bounded Python streams)
    "26f969037aed2bad375fa167bbe9d4e49ead5b900ea152afc353d40c11529af3",
}
_SUPPORTED_PARSE_INPUT_METADATA_SHA256 = {
    # torch 2.9.1, 2.10.0, 2.11.0, and 2.12.x (unchanged)
    "f6c476c9467a32928c8b29c211988c78a14a934bc4cbc5763a3882a7fc3b11f0",
}


def apply_dcp_consolidation_patch():
    """Patch DCP safetensors consolidation for HDFS FUSE and non-floating tensors.

    The original implementation in PyTorch uses r+b mode for random write access:
        with open(output_file, "r+b") as output_stream:
            output_stream.seek(0, os.SEEK_END)
            ...

    This is not supported by some append only file systems (e.g., HDFS via FUSE).
    This patch replaces the function to use append mode instead:

        with open(output_file, "ab") as output_stream:
            ...

    PyTorch also computes every tensor's byte size with ``torch.finfo`` during
    consolidation. This fails for valid safetensors dtypes such as int64 and
    bool. The patched metadata parser uses ``Tensor.element_size()`` instead,
    which handles every torch dtype supported by safetensors.

    Note: Append mode requires tensors to be processed in offset order, which
    is already ensured by sorting tensors before writing.

    The patch uses types.FunctionType to create a new function with __globals__
    bound to the target module, enabling access to internal functions like
    _get_dcp_custom_metadata and _write_sub_tensor_to_file_optimized.
    """
    global _dcp_consolidation_patch_applied

    if _dcp_consolidation_patch_applied:
        return

    # Verify torch version matches a known-compatible implementation.
    import torch

    if not torch.__version__.startswith(_SUPPORTED_TORCH_VERSION_PREFIXES):
        raise RuntimeError(
            f"DCP consolidation patch requires torch {_SUPPORTED_TORCH_VERSION_PREFIXES}, "
            f"but got {torch.__version__}. Please update the patch or verify compatibility."
        )

    import torch.distributed.checkpoint._consolidate_hf_safetensors as hf_module

    if not hasattr(hf_module, "_process_output_file"):
        raise RuntimeError(
            f"torch.distributed.checkpoint._consolidate_hf_safetensors does not have "
            f"_process_output_file attribute. Please verify torch {_SUPPORTED_TORCH_VERSION_PREFIXES} compatibility."
        )

    if not hasattr(hf_module, "_parse_input_metadata"):
        raise RuntimeError(
            "torch.distributed.checkpoint._consolidate_hf_safetensors does not have "
            f"_parse_input_metadata attribute. Please verify torch {_SUPPORTED_TORCH_VERSION_PREFIXES} compatibility."
        )

    process_output_file = hf_module._process_output_file
    process_output_file_args = tuple(inspect.signature(process_output_file).parameters)
    if process_output_file_args != _EXPECTED_PROCESS_OUTPUT_FILE_ARGS:
        raise RuntimeError(
            "torch.distributed.checkpoint._consolidate_hf_safetensors._process_output_file "
            f"signature changed from {_EXPECTED_PROCESS_OUTPUT_FILE_ARGS} to {process_output_file_args}. "
            "Please update the DCP consolidation patch."
        )

    process_output_file_source = inspect.getsource(process_output_file)
    process_output_file_hash = hashlib.sha256(process_output_file_source.encode()).hexdigest()
    if process_output_file_hash not in _SUPPORTED_PROCESS_OUTPUT_FILE_SHA256:
        raise RuntimeError(
            "torch.distributed.checkpoint._consolidate_hf_safetensors._process_output_file "
            f"source hash {process_output_file_hash} is not in the verified set. "
            "Please update the DCP consolidation patch."
        )

    parse_input_metadata = hf_module._parse_input_metadata
    parse_input_metadata_args = tuple(inspect.signature(parse_input_metadata).parameters)
    if parse_input_metadata_args != _EXPECTED_PARSE_INPUT_METADATA_ARGS:
        raise RuntimeError(
            "torch.distributed.checkpoint._consolidate_hf_safetensors._parse_input_metadata "
            f"signature changed from {_EXPECTED_PARSE_INPUT_METADATA_ARGS} to {parse_input_metadata_args}. "
            "Please update the DCP consolidation patch."
        )

    parse_input_metadata_source = inspect.getsource(parse_input_metadata)
    parse_input_metadata_hash = hashlib.sha256(parse_input_metadata_source.encode()).hexdigest()
    if parse_input_metadata_hash not in _SUPPORTED_PARSE_INPUT_METADATA_SHA256:
        raise RuntimeError(
            "torch.distributed.checkpoint._consolidate_hf_safetensors._parse_input_metadata "
            f"source hash {parse_input_metadata_hash} is not in the verified set. "
            "Please update the DCP consolidation patch."
        )

    # Define the replacement function logic
    # This is a modified version of torch.distributed.checkpoint._consolidate_hf_safetensors._process_output_file
    # Original: https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/checkpoint/_consolidate_hf_safetensors.py
    # Key change: Use append mode ("ab") instead of read-write mode ("r+b") for HDFS FUSE compatibility
    # Second change: every input shard is opened once per output file. Upstream opens
    # and maps each shard again for every tensor it holds; with FSDP every tensor is
    # in every rank's shard, and on HDFS FUSE those opens dominate (~1 MB/s observed).
    # Third change: stream contiguous dim-0 whole-row shards directly to the output file
    # in bounded chunks instead of allocating a full-tensor bytearray in host RAM, so
    # large carried or row-sharded tensors do not OOM the consolidating rank.
    def _process_output_file_impl(output_file, output_data, input_files_data):
        """Consolidate sharded safetensor slices into ``output_file`` with up to 32 pinned input streams."""
        copy_chunk_bytes = 64 << 20
        sorted_tensors = sorted(output_data.fqn_data.items(), key=lambda x: x[1].offset_in_file)
        input_streams = {}

        def _get_input_stream(safetensors_file):
            stream = input_streams.get(safetensors_file)
            if stream is not None:
                return stream, False
            if len(input_streams) < 32:
                stream = input_streams[safetensors_file] = open(safetensors_file, "rb")
                return stream, False
            return open(safetensors_file, "rb"), True

        def _stream_slice(safetensors_file, read_offset, read_length, output_stream, tensor_fqn):
            stream, should_close = _get_input_stream(safetensors_file)
            try:
                stream.seek(read_offset)
                remaining = read_length
                while remaining > 0:
                    chunk = stream.read(min(copy_chunk_bytes, remaining))
                    if not chunk:
                        raise EOFError(
                            f"Unexpected EOF while reading {tensor_fqn!r} from {safetensors_file} "
                            f"({remaining} bytes remaining)."
                        )
                    output_stream.write(chunk)
                    remaining -= len(chunk)
            finally:
                if should_close:
                    stream.close()

        def _ordered_contiguous_dim0_shards(shard_entries, target_shape, dtype_size, expected_total_bytes):
            if not target_shape or not shard_entries:
                return None
            ndim = len(target_shape)
            tail_shape = target_shape[1:]
            # Keep the last shard for any duplicate (offset, shape) to match upstream overwrite semantics.
            dedup = {}
            for entry in shard_entries:
                _, _, read_length, saved_offsets, shard_shape = entry
                if (
                    len(saved_offsets) != ndim
                    or len(shard_shape) != ndim
                    or any(offset != 0 for offset in saved_offsets[1:])
                    or list(shard_shape[1:]) != tail_shape
                    or read_length != math.prod(shard_shape) * dtype_size
                ):
                    return None
                if shard_shape[0] == 0:
                    continue
                dedup[(tuple(saved_offsets), tuple(shard_shape))] = entry

            ordered = sorted(dedup.values(), key=lambda item: item[3][0])
            next_row = 0
            streamed_bytes = 0
            for _, _, read_length, saved_offsets, shard_shape in ordered:
                if saved_offsets[0] != next_row:
                    return None
                next_row += shard_shape[0]
                streamed_bytes += read_length
            if next_row != target_shape[0] or streamed_bytes != expected_total_bytes:
                return None
            return ordered

        try:
            with open(output_file, "ab") as output_stream:  # Changed from "r+b"
                for tensor_fqn, tensor_fqn_data in sorted_tensors:
                    target_shape = list(tensor_fqn_data.shape_in_file)
                    dtype_size = tensor_fqn_data.dtype_size
                    expected_total_bytes = math.prod(target_shape) * dtype_size
                    if expected_total_bytes == 0:
                        continue

                    shard_entries = []
                    for safetensors_file in input_files_data:
                        file_metadata = input_files_data[safetensors_file].metadata
                        if tensor_fqn not in file_metadata:
                            continue
                        input_metadata_size = input_files_data[safetensors_file].metadata_size
                        metadata = file_metadata[tensor_fqn]
                        data_offsets = metadata[DATA_OFFSETS_KEY]
                        read_offset = input_metadata_size + data_offsets[0]
                        read_length = data_offsets[1] - data_offsets[0]
                        fqn_custom_metadata = _get_dcp_custom_metadata(file_metadata)[tensor_fqn]
                        shard_entries.append(
                            (
                                safetensors_file,
                                read_offset,
                                read_length,
                                fqn_custom_metadata[SAVED_OFFSETS_KEY],
                                metadata[SHAPE_KEY],
                            )
                        )

                    ordered_shards = _ordered_contiguous_dim0_shards(
                        shard_entries, target_shape, dtype_size, expected_total_bytes
                    )
                    if ordered_shards is not None:
                        for safetensors_file, read_offset, read_length, _, _ in ordered_shards:
                            _stream_slice(safetensors_file, read_offset, read_length, output_stream, tensor_fqn)
                        continue

                    full_tensor_mv = memoryview(bytearray(expected_total_bytes))
                    for safetensors_file, read_offset, read_length, saved_offsets, shard_shape in shard_entries:
                        stream, should_close = _get_input_stream(safetensors_file)
                        try:
                            stream.seek(read_offset)
                            data_to_write = stream.read(read_length)
                        finally:
                            if should_close:
                                stream.close()

                        # Resolved from hf_module's globals at runtime
                        _write_sub_tensor_to_file_optimized(
                            full_tensor_mv,
                            data_to_write,
                            dtype_size,
                            target_shape,
                            saved_offsets,
                            shard_shape,
                        )

                    output_stream.write(full_tensor_mv)
        finally:
            for input_stream in input_streams.values():
                input_stream.close()

    def _parse_input_metadata_impl(input_files_data, output_files_data):
        """Parse input safetensor shard metadata using element_size() and F8_E8M0 fallback."""
        from safetensors.torch import _getdtype as _safetensors_getdtype

        def _getdtype(dtype_str: str) -> torch.dtype:
            """Resolve safetensors dtype string to torch.dtype with F8_E8M0 support."""
            # Older safetensors releases cannot name e8m0, which block-scaled checkpoints store.
            if dtype_str == "F8_E8M0" and hasattr(torch, "float8_e8m0fnu"):
                return torch.float8_e8m0fnu
            return _safetensors_getdtype(dtype_str)

        fqn_to_size_mapping = {}

        for file_data in input_files_data.values():
            safetensors_metadata = file_data.metadata
            dcp_sharding_info = _get_dcp_custom_metadata(safetensors_metadata)
            if not dcp_sharding_info:
                raise ValueError(
                    "No DCP custom metadata found in safetensors file. "
                    "The file must be saved with DCP to be consolidated."
                )

            for key, val in safetensors_metadata.items():
                if key == DEFAULT_EXTRA_METADATA_KEY:
                    continue

                sizes = val[SHAPE_KEY]
                offsets = dcp_sharding_info[key][SAVED_OFFSETS_KEY]

                if key not in fqn_to_size_mapping:
                    cur_size = [size + offset for size, offset in zip(sizes, offsets)]
                    fqn_to_size_mapping[key] = (cur_size, val[DTYPE_KEY])
                else:
                    cur_size = fqn_to_size_mapping[key][0]
                    for i in range(len(sizes)):
                        cur_size[i] = max(cur_size[i], sizes[i] + offsets[i])

        for fqn, tensor_info in fqn_to_size_mapping.items():
            tensor_size, dtype_str = tensor_info
            dtype_size = torch.empty((), dtype=_getdtype(dtype_str)).element_size()
            for output_data in output_files_data.values():
                if fqn in output_data.fqn_data:
                    output_data.fqn_data[fqn] = _FqnData(
                        shape_in_file=tensor_size,
                        dtype_size=dtype_size,
                        dtype_str=dtype_str,
                    )

    # Create a new function with the target module's globals
    # This ensures that internal functions like _write_sub_tensor_to_file_optimized are resolved correctly
    patched_func = types.FunctionType(
        _process_output_file_impl.__code__,
        hf_module.__dict__,  # Use target module's globals for symbol resolution
        _process_output_file_impl.__name__,
        _process_output_file_impl.__defaults__,
        _process_output_file_impl.__closure__,
    )

    patched_parse_input_metadata = types.FunctionType(
        _parse_input_metadata_impl.__code__,
        hf_module.__dict__,
        _parse_input_metadata_impl.__name__,
        _parse_input_metadata_impl.__defaults__,
        _parse_input_metadata_impl.__closure__,
    )

    hf_module._process_output_file = patched_func
    hf_module._parse_input_metadata = patched_parse_input_metadata
    _dcp_consolidation_patch_applied = True
