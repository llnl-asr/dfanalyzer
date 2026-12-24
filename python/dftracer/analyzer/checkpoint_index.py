"""Index stored checkpoints by file, view, and time settings."""

import fcntl
import json
from pathlib import Path

from .utils.file_utils import write_json_atomic

INDEX_FILENAME = "manifest.json"
INDEX_VERSION = 1


def _read_index(path: Path) -> dict | None:
    try:
        with path.open(encoding="utf-8") as source:
            index = json.load(source)
    except FileNotFoundError:
        return None
    if (
        not isinstance(index, dict)
        or index.get("version") != INDEX_VERSION
        or not isinstance(index.get("checkpoints"), dict)
    ):
        raise ValueError(f"Unsupported checkpoint index: {path}")
    return index


def record_checkpoint(
    directory: str, filename: str, parts: tuple[str, ...], time_settings: tuple[float, float]
) -> None:
    """Register a checkpoint after its file has been written or successfully read."""
    path = Path(directory) / INDEX_FILENAME
    entry = {
        "kind": parts[0],
        "view_parts": list(parts[1:]),
        "time_granularity": time_settings[0],
        "time_resolution": time_settings[1],
    }
    index = _read_index(path)
    if index is not None and index["checkpoints"].get(filename) == entry:
        return

    # Lock a separate file because publishing the JSON replaces its inode.
    with path.with_name(".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = _read_index(path)
        if index is None:
            index = _read_index(path.with_name("checkpoint-index.json")) or {
                "version": INDEX_VERSION,
                "checkpoints": {},
            }
        elif index["checkpoints"].get(filename) == entry:
            return
        index["checkpoints"][filename] = entry
        write_json_atomic(path, index, indent=2)
