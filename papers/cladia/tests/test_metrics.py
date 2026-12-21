"""A two-epoch synthetic rank whose metrics can be worked out by hand."""
import gzip
import json

import pytest

from cladia.metrics import analyze_run, run_row

MAIN, WORKER = 11, 22


def ev(name, cat, tid, ts, dur, **args):
    d = dict(id=0, name=name, cat=cat, pid=1, tid=tid, ts=ts, dur=dur, ph="X")
    if args:
        d["args"] = args
    return d


def epoch_events(t0, epoch):
    return [
        ev("epoch.block", "dlio", MAIN, t0, 100),
        ev("PyTorchFramework.compute", "ai_framework", MAIN, t0 + 10, 30, epoch=epoch),
        ev("PyTorchFramework.compute", "ai_framework", MAIN, t0 + 60, 30, epoch=epoch),
        ev("read", "POSIX", WORKER, t0 + 0, 20),
        ev("read", "POSIX", WORKER, t0 + 35, 15),
        ev("open", "POSIX", WORKER, t0 + 0, 5),            # ignored POSIX call
        ev("TorchDataset.__getitem__", "data", WORKER, t0, 55),
    ]


def write_trace(path, gz):
    lines = ["["] + [json.dumps(e) for e in epoch_events(0, 1) + epoch_events(100, 2)] + ["]"]
    text = "\n".join(lines) + "\n"
    if gz:
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)


@pytest.mark.parametrize("gz", [False, True], ids=["plain-json", "gzip-dftracer-utils"])
def test_hand_computed_epoch(tmp_path, gz):
    write_trace(tmp_path / ("trace-0-of-1.pfw" + (".gz" if gz else "")), gz)
    shards = analyze_run(str(tmp_path), workers=1, index_dir=str(tmp_path / "index"))
    assert len(shards) == 1
    assert not (tmp_path / ".dftindex").exists()
    sh = shards[0]
    assert sh["window_source"] == "explicit_epoch_event"
    assert sh["main_tid"] == str(MAIN)
    e1 = sh["epochs"][0]
    # compute covers [10,40) + [60,90) = 60 of 100
    assert e1["stall"] == pytest.approx(0.4)
    # POSIX reads [0,20) + [35,50) = 35; overlap with compute 10 + 5 -> unoverlapped 20
    assert e1["act_RP"] == pytest.approx(0.35)
    assert e1["un_RP"] == pytest.approx(0.20)
    # per-sample work [0,55): unoverlapped [0,10) + [40,55) = 25
    assert e1["un_ITEM"] == pytest.approx(0.25)
    # nesting: POSIX leaves [0,10) + [40,50) unoverlapped; per-sample work extends it to [40,55): +5
    assert e1["s_posix"] == pytest.approx(0.20)
    assert e1["s_loader"] == pytest.approx(0.05)
    # idle stall: [55,60) and [90,100) -> 15
    assert e1["s_idle"] == pytest.approx(0.15)
    assert e1["n_steps"] == 2


def test_run_row_uses_steady_epochs(tmp_path):
    write_trace(tmp_path / "trace-0-of-1.pfw", gz=False)
    row = run_row(analyze_run(str(tmp_path), workers=1))
    assert row["status"] == "OK"
    assert row["steady_source"] == "steady_epochs_ge2"
    assert row["n_epochs_total"] == 2 and row["n_epochs_steady"] == 1
    assert row["E_med"] == pytest.approx(0.4)
    assert row["E_posix_med"] == pytest.approx(0.2)
    # 40 us exposed over 2 steps against 30 us of compute per step
    assert row["exposure_ratio_med"] == pytest.approx(20 / 30)
