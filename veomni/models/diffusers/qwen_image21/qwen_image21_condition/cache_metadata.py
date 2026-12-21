"""Identify the frozen components used to produce Qwen-Image 2.1 conditions."""

import argparse
import hashlib
import json
import shlex
from pathlib import Path

from transformers.utils.hub import extract_commit_hash

from veomni.utils import logging


logger = logging.get_logger(__name__)
MANIFEST_NAME = "qwen_image21_condition_manifest.json"
DEFAULT_SUBFOLDERS = ("processor", "text_encoder", "vae")


def snapshot_manifest(root, subfolders=DEFAULT_SUBFOLDERS, *, previous=None, metadata_only=False):
    """Record file digests once so later jobs can identify unchanged local checkpoints."""
    previous = previous or {}
    # An offline snapshot can contain just the manifest and the VAE config.
    files = dict(previous) if metadata_only else {}
    for name in subfolders:
        folder = root / name
        for path in folder.rglob("*"):
            if (
                path.suffix not in {".bin", ".safetensors", ".json", ".txt", ".model", ".jinja", ".tiktoken"}
                or not path.is_file()
            ):
                continue
            key = path.relative_to(root).as_posix()
            stat = path.stat()
            stamp = [stat.st_size, stat.st_mtime_ns]
            cached = previous.get(key)
            if cached and cached[:2] == stamp:
                files[key] = cached
            else:
                with path.open("rb") as stream:
                    files[key] = [*stamp, hashlib.file_digest(stream, "sha256").hexdigest()]
        if not any(key.startswith(f"{name}/") for key in files):
            raise ValueError(
                f"Missing Qwen-Image 2.1 condition files for {name}. Copy {MANIFEST_NAME} from the encoder snapshot for offline training."
            )
    return files


def condition_fingerprint(config, vae_config, commit, *, metadata_only):
    root = Path(config.base_model_path)
    subfolders = (config.processor_subfolder, config.text_encoder_subfolder, config.vae_subfolder)
    manifest = root / MANIFEST_NAME
    if config.force_rehash and commit is not None:
        raise ValueError("force_rehash requires a complete local snapshot outside the Hub cache.")
    stored = {}
    if not config.force_rehash and manifest.is_file():
        stored = json.loads(manifest.read_text(encoding="utf-8"))
    source = commit
    if source is None and stored.get("hub_commit"):
        # Only a thin offline copy can use a commit without checking local encoder files.
        vae_metadata = root / config.vae_subfolder / "config.json"
        if not metadata_only or any(
            path.is_file() and path != vae_metadata for name in subfolders for path in (root / name).rglob("*")
        ):
            raise ValueError(
                "A Hub commit manifest identifies a metadata-only copy. Generate a local condition manifest "
                "with cache_metadata for this model directory before using its component files."
            )
        source = stored["hub_commit"]
    if source is None:
        previous = stored.get("files")
        if not previous and not config.force_rehash:
            command = ["python", "-m", __name__, str(root)]
            if subfolders != DEFAULT_SUBFOLDERS:
                command.extend(["--subfolders", *subfolders])
            logger.warning_once(
                "No cached Qwen-Image 2.1 component hashes found in %s. Each rank hashes the component files "
                "at every startup. To reuse the hashes, run `%s` once before launching the job.",
                root,
                shlex.join(command),
            )
        files = snapshot_manifest(root, subfolders, previous=previous, metadata_only=metadata_only)
        source = {name: entry[2] for name, entry in files.items()}
    identity = {
        "source": source,
        "subfolders": subfolders,
        "mean": vae_config["latents_mean"],
        "std": vae_config["latents_std"],
        "preprocessing": {
            key: getattr(config, key)
            for key in (
                "height",
                "width",
                "max_pixels",
                "enable_edit",
                "max_sequence_length",
                "text_encoder_dtype",
                "vae_dtype",
                "text_encoder_attn_implementation",
            )
        },
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to the condition manifest in the snapshot directory.")
    parser.add_argument("--subfolders", nargs="+", default=DEFAULT_SUBFOLDERS)
    args = parser.parse_args()
    commit = extract_commit_hash(str(args.snapshot.absolute() / "model_index.json"), None)
    revisions = {"hub_commit": commit} if commit else {"files": snapshot_manifest(args.snapshot, args.subfolders)}
    destination = args.output or args.snapshot / MANIFEST_NAME
    destination.write_text(json.dumps(revisions, indent=2, sort_keys=True) + "\n", encoding="utf-8")
