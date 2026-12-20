"""Read the classified events of one DFTracer trace shard.

A shard is one rank's trace file (`trace-<i>-of-<n>.pfw[.gz]`): its main process and its loader
workers. Compressed shards (DFTRACER_TRACE_COMPRESSION=1) are read with dftracer-utils. Plain
shards are read line by line as JSON, which is slower; compress traces when you can.

dftracer-utils keeps an index of each compressed file. Cladia keeps these indexes in
`index_dir`, one per shard file, by default under $XDG_CACHE_HOME/cladia/dftindex (~/.cache/...),
so trace folders are never written to.
"""
import gzip
import hashlib
import json
import os
import re
from pathlib import Path

from .layers import LayerMap

def default_index_dir():
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "cladia" / "dftindex"


_DIGITS = re.compile(r"\d+")
_COLUMNS = ("name", "cat", "pid", "tid", "ts", "dur", "args.epoch")


def _epoch_number(value):
    if value is None:
        return -1
    m = _DIGITS.match(str(value))
    return int(m.group()) if m else -1


def _records_dftracer_utils(path, threads, index_dir):
    from dftracer.utils import Runtime, TraceViewer, set_default_runtime

    # dftracer-utils keeps one index store per directory, which concurrent readers must not
    # share: give each shard its own. Key it on the file's path, size and modification time, so
    # shards of different runs never share an index and a rewritten trace gets a new one.
    st = os.stat(path)
    ident = f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}"
    key = hashlib.sha256(ident.encode()).hexdigest()[:16]
    shard_dir = Path(index_dir or default_index_dir()) / f"{Path(path).name}.{key}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    index_path = str(shard_dir / "index")
    with Runtime(threads=threads, io_threads=1) as runtime:
        set_default_runtime(runtime)
        view = TraceViewer(str(path), index_path=index_path, runtime=runtime).select(*_COLUMNS)
        for frame in view.stream(batch_size=65536):
            cols = frame.to_dict()
            yield from zip(*(cols[k] for k in _COLUMNS))


def _records_json_lines(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as f:
        for line in f:
            line = line.strip().rstrip(",")
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            args = ev.get("args")
            epoch = args.get("epoch") if isinstance(args, dict) else None
            yield (ev.get("name"), ev.get("cat"), ev.get("pid"), ev.get("tid"), ev.get("ts"), ev.get("dur"), epoch)


def read_shard(path, layer_map=None, threads=1, index_dir=None):
    """Classified events of one shard.

    Returns (rows, compute_by_tid): rows are (tid, layer key, ts, dur, epoch) with times in
    microseconds and epoch -1 unless it is a compute event that carries one; compute_by_tid counts
    compute events per thread, which identifies the main (training) thread.
    """
    layer_map = layer_map or LayerMap()
    if str(path).endswith(".gz"):
        records = _records_dftracer_utils(path, threads, index_dir)
    else:
        records = _records_json_lines(path)
    rows, compute_by_tid = [], {}
    for name, cat, pid, tid, ts, dur, epoch in records:
        if name is None or cat is None or pid is None or tid is None or ts is None or dur is None:
            continue
        key = layer_map.classify(name, cat, dur)
        if key is None:
            continue
        tid = str(tid)
        ep = -1
        if key == "C":
            compute_by_tid[tid] = compute_by_tid.get(tid, 0) + 1
            ep = _epoch_number(epoch)
        rows.append((tid, key, int(ts), int(dur), ep))
    return rows, compute_by_tid
