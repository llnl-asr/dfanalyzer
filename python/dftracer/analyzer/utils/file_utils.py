import hashlib
import json
import os
import tempfile
from pathlib import Path


def dir_hash(directory: str):
    md5 = hashlib.md5()
    for root, dirs, files in os.walk(directory):
        for file in files:
            path = os.path.join(root, file)
            modify_time = os.path.getmtime(path)
            md5.update(f"{path}{modify_time}".encode())
    return md5.hexdigest()


def ensure_dir(directory: str):
    Path(directory).mkdir(parents=True, exist_ok=True)


def write_json_atomic(path: str | Path, data: dict, *, indent: int | None = None) -> None:
    """Publish a complete JSON file in one rename."""
    target = Path(path)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        staged = Path(staging) / target.name
        with staged.open("w", encoding="utf-8") as output:
            json.dump(data, output, indent=indent)
            output.write("\n")
        staged.replace(target)
