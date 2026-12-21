"""Read the I/O events of DFTracer trace shards for DFAnalyzer's layer views.

The layer summaries (`layer_summary.py`) need, for every POSIX/STDIO event, the path of the file it
touched, which DFTracer stores as a hash with the path in a metadata ("FH") event. The interval
reader (`trace.py`) does not need paths, so this module reads the shards a second time, as JSON
lines, keeping only the events the summaries use: POSIX/STDIO calls, reader events, `preprocess`
events and the events that mark epochs.
"""
import gzip
import json
import re

import numpy as np
import pandas as pd

# Events that mark an epoch, per DFAnalyzer preset (the preset's `epoch` layer).
EPOCH_EVENT = {
    "dlio": lambda name, cat: name == "DLIOBenchmark._train",
    "ai": lambda name, cat: cat == "pipeline" and name.startswith("epoch"),
}

_TS = re.compile(r'"ts":\s*(\d+)')


def _kept(name, cat, is_epoch):
    return "posix" in cat or "stdio" in cat or cat == "reader" or name == "preprocess" or is_epoch(name, cat)


def read_io_events(path, preset):
    """Read one shard.

    Returns (records, files, hosts, tmin): `records` has one row per kept event (name, cat, pid,
    tid, ts, dur, ret, size_sum, offset, has_args, fhash, hhash); `files` and `hosts` map hashes
    to paths and host names, from this shard's metadata; `tmin` is the earliest start time of any
    event with a duration in the shard (the run's time origin is the minimum over its shards).
    """
    is_epoch = EPOCH_EVENT[preset]
    rows, files, hosts = [], {}, {}
    tmin = None
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as f:
        for line in f:
            if '"ph":"M"' in line or '"ph": "M"' in line:
                ev = _parse(line)
                if ev and ev.get("name") in ("FH", "HH"):
                    args = ev.get("args") or {}
                    if "value" in args and "name" in args:
                        (files if ev["name"] == "FH" else hosts)[str(args["value"])] = args["name"]
                continue
            if '"dur"' not in line:
                continue
            m = _TS.search(line)
            if m is None:
                continue
            ts = int(m.group(1))
            tmin = ts if tmin is None or ts < tmin else tmin
            ev = _parse(line)
            if ev is None or "dur" not in ev:
                continue
            name, cat = str(ev.get("name", "")), str(ev.get("cat", ""))
            if not _kept(name, cat.lower(), is_epoch):
                continue
            args = ev.get("args")
            a = args if isinstance(args, dict) else {}
            rows.append((name, cat, int(ev["pid"]), int(ev["tid"]), int(ev["ts"]), int(ev["dur"]),
                         _num(a.get("ret")), _num(a.get("size_sum")), _num(a.get("offset")), args is not None,
                         _hash(a.get("fhash")), _hash(a.get("hhash"))))
    records = pd.DataFrame(rows, columns=["name", "cat", "pid", "tid", "ts", "dur", "ret", "size_sum", "offset",
                                          "has_args", "fhash", "hhash"])
    return records, files, hosts, tmin


def resolve_names(records, files, hosts):
    """Add `file_name` and `host_name` columns from the hash maps (missing where a hash is unknown)."""
    out = records.copy()
    out["file_name"] = out["fhash"].map(files)
    out["host_name"] = out["hhash"].map(hosts)
    out["file_hash"] = out["fhash"]
    out["host_hash"] = out["hhash"]
    return out


def _parse(line):
    line = line.strip().rstrip(",")
    if not line.startswith("{"):
        return None
    try:
        return json.loads(line)
    except ValueError:
        return None


def _num(value):
    if isinstance(value, bool) or value is None:
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    return np.nan


def _hash(value):
    return None if value is None else str(value)
