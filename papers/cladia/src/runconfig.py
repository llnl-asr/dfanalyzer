"""What Cladia needs to know about a run besides its trace: the run description `run.json`.

A run directory holds the DFTracer trace files and a `run.json` such as:

    {
      "preset": "dlio",                          # trace event naming: "dlio" (plain DLIO) or "ai"
      "dlio_config": ".hydra/config.yaml",       # optional: DLIO's resolved config, read for unset fields
      "framework": "pytorch",
      "nodes": 2, "ranks": 8,                    # optional: counted from the trace when absent
      "workers": 4, "read_threads": 4, "prefetch": 2, "batch_size": 16, "epochs": 5,
      "computation_time": 0.3,                   # DLIO's emulated compute per step, seconds
      "dataset": {"format": "npz", "num_files_train": 168, "num_samples_per_file": 1,
                  "record_length_bytes": 146600628, "transfer_size": null},
      "checkpoint": {"every_steps": null, "every_epochs": 2, "location": "/scratch/ckpt",
                     "tier": "shared"},           # tier: "shared" or "local"; see storage_tier()
      "stats_timezone": "America/Los_Angeles"    # zone of DLIO's per-epoch stats timestamps
    }

Every field is optional. A value written in run.json wins over the one read from `dlio_config`.
Paths in run.json are relative to the run directory.
"""
import json
import os

import yaml

FORMATS = ["jpeg", "mmap_indexed_binary", "npy", "npz", "tfrecord"]
TIERS = ("shared", "local")
TIER_RULES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs",
                          "storage_tiers.yaml")

# run.json field -> key in DLIO's resolved config (.hydra/config.yaml, under `workload`)
DLIO_KEYS = {
    "framework": "framework",
    "workers": "reader.read_threads",
    "read_threads": "reader.read_threads",
    "prefetch": "reader.prefetch_size",
    "batch_size": "reader.batch_size",
    "epochs": "train.epochs",
    "computation_time": "train.computation_time",
    "dataset.format": "dataset.format",
    "dataset.num_files_train": "dataset.num_files_train",
    "dataset.num_samples_per_file": "dataset.num_samples_per_file",
    "dataset.record_length_bytes": "dataset.record_length_bytes",
    "dataset.transfer_size": "reader.transfer_size",
    "checkpoint.every_steps": "checkpoint.steps_between_checkpoints",
    "checkpoint.every_epochs": "checkpoint.epochs_between_checkpoints",
    "checkpoint.location": "checkpoint.checkpoint_folder",
}


def _flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def dlio_values(config_path):
    """The run.json fields that DLIO's resolved config sets (flat keys such as `dataset.format`)."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}
    flat = _flatten(cfg.get("workload", cfg))
    return {field: flat[key] for field, key in DLIO_KEYS.items() if flat.get(key) is not None}


def load_run(run_dir):
    """The run description of `run_dir` as flat fields (`dataset.format`, `checkpoint.tier`, ...)."""
    path = os.path.join(run_dir, "run.json")
    given = {}
    if os.path.exists(path):
        with open(path) as f:
            given = _flatten(json.load(f))
    run = {}
    if given.get("dlio_config"):
        run.update(dlio_values(os.path.join(run_dir, given["dlio_config"])))
    run.update({k: v for k, v in given.items() if v is not None})
    run.setdefault("preset", "dlio")
    return run


def _rules(path=TIER_RULES):
    with open(path) as f:
        return yaml.safe_load(f)


def mount_fstype(path, mounts="/proc/mounts"):
    """File-system type of the mount that holds `path` (longest matching mount point), or None."""
    try:
        with open(mounts) as f:
            entries = [line.split()[1:3] for line in f if len(line.split()) >= 3]
    except OSError:
        return None
    path = os.path.realpath(path)
    best = None
    for point, fstype in entries:
        point = point.replace("\\040", " ")
        if path == point or path.startswith(point.rstrip("/") + "/"):
            if best is None or len(point) > len(best[0]):
                best = (point, fstype)
    return best[1] if best else None


def storage_tier(location=None, fstype=None, rules=None):
    """`shared` or `local` for a checkpoint location, or None when it cannot be told.

    The file-system type decides when known (the collection kit records it). Otherwise the path
    prefixes in configs/storage_tiers.yaml decide; add your site's prefixes there.
    """
    rules = rules or _rules()
    if fstype:
        for tier in TIERS:
            if fstype in rules["fstypes"].get(tier, []):
                return tier
    if location:
        for tier in TIERS:
            if any(str(location).startswith(p) for p in rules["prefixes"].get(tier, []) or []):
                return tier
    return None


def run_tier(run, rules=None):
    """The storage tier of a run: the one written in run.json, else storage_tier() of its checkpoint."""
    tier = run.get("checkpoint.tier")
    if tier is not None:
        if tier not in TIERS:
            raise ValueError(f"checkpoint.tier must be one of {TIERS}, not {tier!r}")
        return tier
    return storage_tier(run.get("checkpoint.location"), run.get("checkpoint.fstype"), rules)
