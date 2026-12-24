"""Index stored checkpoints by file, view, and time settings."""

import fcntl
import json
from pathlib import Path

from .utils.file_utils import write_json_atomic

INDEX_FILENAME = "manifest.json"
INDEX_VERSION = 1


def is_checkpoint_manifest(data: object) -> bool:
    """Distinguish a checkpoint manifest from a trace-group manifest."""
    return isinstance(data, dict) and "checkpoints" in data and "groups" not in data


def _read_json(path: Path) -> dict | None:
    try:
        with path.open(encoding="utf-8") as source:
            return json.load(source)
    except FileNotFoundError:
        return None


def _check_index(path: Path, index: object) -> None:
    if (
        not isinstance(index, dict)
        or index.get("version") != INDEX_VERSION
        or not isinstance(index.get("checkpoints"), dict)
    ):
        raise ValueError(f"Unsupported checkpoint index: {path}")


def _locate_index(directory: Path) -> tuple[Path, dict | None]:
    alternate = directory / "checkpoint-manifest.json"
    index = _read_json(alternate)
    if index is not None:
        _check_index(alternate, index)
        return alternate, index

    path = directory / INDEX_FILENAME
    index = _read_json(path)
    if index is not None and not is_checkpoint_manifest(index):
        return alternate, None
    if index is not None:
        _check_index(path, index)
    return path, index


def record_checkpoint(
    directory: str, filename: str, parts: tuple[str, ...], time_settings: tuple[float, float]
) -> None:
    """Register a checkpoint after its file has been written or successfully read."""
    root = Path(directory)
    entry = {
        "kind": parts[0],
        "view_parts": list(parts[1:]),
        "time_granularity": time_settings[0],
        "time_resolution": time_settings[1],
    }
    _, index = _locate_index(root)
    if index is not None and index["checkpoints"].get(filename) == entry:
        return

    # Lock a separate file because publishing the JSON replaces its inode.
    with (root / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path, index = _locate_index(root)
        if index is None:
            legacy = root / "checkpoint-index.json"
            index = _read_json(legacy)
            if index is None:
                index = {"version": INDEX_VERSION, "checkpoints": {}}
            else:
                _check_index(legacy, index)
        elif index["checkpoints"].get(filename) == entry:
            return
        index["checkpoints"][filename] = entry
        write_json_atomic(path, index, indent=2)
