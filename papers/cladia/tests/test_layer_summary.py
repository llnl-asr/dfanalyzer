"""Layer summaries of a two-epoch synthetic rank, worked out by hand."""
import gzip
import json
import math

import pytest

from cladia.events import read_io_events
from cladia.layer_summary import layer_summary

S = 1_000_000          # microseconds per second
T0 = 1_000 * S         # trace clock at the first epoch's start
FILE, CKPT, HOST = 101, 202, 303


def ev(name, cat, ts, dur, **args):
    d = dict(id=0, name=name, cat=cat, pid=1, tid=1, ts=T0 + ts, dur=dur, ph="X")
    if args:
        d["args"] = dict(hhash=HOST, **args)
    return d


def meta(name, value, label):
    return dict(id=0, name=name, cat="dftracer", pid=1, tid=1, ph="M", args=dict(name=label, value=value))


def epoch(t):
    """One 10 s epoch starting at t: a read (1 s, then 2 s in epoch 2), a checkpoint write, one sample."""
    first = t == 0
    out = [
        ev("DLIOBenchmark._train", "dlio_benchmark", t, 10 * S),
        ev("read", "POSIX", t + 1 * S, (1 if first else 2) * S, ret=4096 if first else 8192, fhash=FILE),
        ev("write", "POSIX", t + 5 * S, 1 * S, ret=100, fhash=CKPT),
        ev("NPZReader.get_sample", "reader", t + 3 * S, S // 5),
        ev("NPZReader.preprocess", "reader", t + 4 * S, S // 10),
    ]
    if first:
        out.append(ev("open64", "POSIX", t + 2 * S, S // 2, ret=3, fhash=FILE))
    return out


def write_trace(path):
    events = [meta("FH", FILE, "/x/data/f1"), meta("FH", CKPT, "/x/checkpoint/c1"), meta("HH", HOST, "node0"),
              ev("TFFramework.compute", "ai_framework", -5, 1)] + epoch(0) + epoch(10 * S)
    with gzip.open(path, "wt") as f:
        f.write("\n".join(["["] + [json.dumps(e) for e in events] + ["]"]) + "\n")


def test_read_io_events(tmp_path):
    write_trace(tmp_path / "trace-0-of-1.pfw.gz")
    records, files, hosts, tmin = read_io_events(tmp_path / "trace-0-of-1.pfw.gz", "dlio")
    assert files == {str(FILE): "/x/data/f1", str(CKPT): "/x/checkpoint/c1"} and hosts == {str(HOST): "node0"}
    assert tmin == T0 - 5                                     # the compute event: not kept, but it sets the origin
    assert "TFFramework.compute" not in set(records.name)
    assert len(records) == 11


def test_hand_computed_layer_summary(tmp_path):
    write_trace(tmp_path / "trace-0-of-1.pfw.gz")
    ls, view = layer_summary(str(tmp_path), "dlio", n_ranks=1, epoch_time_s=10.0)
    assert list(view.index) == [1, 2]
    want = {
        # reads: 4096 B in 1 s, then 8192 B in 2 s -> per epoch 6144 B, 1 op, 1.5 s
        "ls_posix_read_bytes": 6144, "ls_posix_read_ops": 1, "ls_posix_read_lat_mean_s": 1.5,
        "ls_posix_read_bw_mean": 4096, "ls_posix_read_time_share": 0.15, "ls_posix_read_op_bytes_mean": 6144,
        "ls_posix_write_bytes": 100, "ls_posix_write_ops": 1, "ls_posix_write_lat_mean_s": 1.0,
        "ls_posix_write_bw_mean": 100, "ls_posix_write_time_share": 0.1, "ls_posix_write_op_bytes_mean": 100,
        # one open in epoch 1 only: epochs without metadata calls are left out of the mean
        "ls_posix_meta_ops": 1, "ls_posix_meta_lat_mean_s": 0.5, "ls_posix_meta_time_share": 0.05,
        "ls_posix_meta_per_read_op": 1,
        "ls_reader_events": 2, "ls_reader_read_lat_mean_s": 1.5,
        "ls_reader_sample_count": 1, "ls_reader_sample_lat_mean_s": 0.2, "ls_reader_sample_time_share": 0.02,
        "ls_reader_preprocess_lat_mean_s": 0.1, "ls_reader_preprocess_time_share": 0.01,
        "ls_checkpoint_bytes": 100, "ls_checkpoint_ops": 1, "ls_checkpoint_lat_mean_s": 1.0,
        "ls_checkpoint_bw_mean": 100, "ls_checkpoint_time_share": 0.1, "ls_checkpoint_op_bytes_mean": 100,
    }
    assert set(ls) == set(want)
    for k, v in want.items():
        assert ls[k] == pytest.approx(v), k


def test_no_epoch_time_gives_no_share(tmp_path):
    write_trace(tmp_path / "trace-0-of-1.pfw.gz")
    ls, _ = layer_summary(str(tmp_path), "dlio", n_ranks=1, epoch_time_s=float("nan"))
    assert math.isnan(ls["ls_posix_read_time_share"]) and ls["ls_posix_read_ops"] == 1
