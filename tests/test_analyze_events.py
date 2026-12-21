"""analyze_events: views from an event table, including epoch views."""
import numpy as np
import pandas as pd
import pytest

from dftracer.analyzer.analysis_utils import split_duration_records_vectorized
from dftracer.analyzer.config import AnalyzerPresetConfigDLIO
from dftracer.analyzer.constants import IOCategory
from dftracer.analyzer.dftracer import DFTracerAnalyzer

S = 1_000_000  # microseconds per second


def records():
    host = dict(host_name="h0")
    data = dict(file_name="/x/data/f1", **host)
    return pd.DataFrame([
        dict(name="DLIOBenchmark._train", cat="dlio_benchmark", pid=1, tid=1, ts=0 * S, dur=10 * S, **host),
        dict(name="DLIOBenchmark._train", cat="dlio_benchmark", pid=1, tid=1, ts=10 * S, dur=10 * S, **host),
        dict(name="read", cat="POSIX", pid=1, tid=1, ts=1 * S, dur=1 * S, ret=4096, **data),
        dict(name="open64", cat="POSIX", pid=1, tid=1, ts=2 * S, dur=S // 2, ret=3, **data),
        dict(name="read", cat="POSIX", pid=1, tid=1, ts=11 * S, dur=2 * S, ret=8192, **data),
        dict(name="write", cat="POSIX", pid=1, tid=1, ts=12 * S, dur=S, ret=100, file_name="/x/checkpoint/c1", **host),
        # outside every epoch: dropped from epoch views
        dict(name="read", cat="POSIX", pid=1, tid=1, ts=25 * S, dur=S, ret=1, **data),
    ])


def test_events_from_records_io_cat_and_size():
    ev = DFTracerAnalyzer.events_from_records(records())
    assert list(ev["cat"].unique()) == ["dlio_benchmark", "posix"]
    assert ev.loc[2, "io_cat"] == IOCategory.READ.value and ev.loc[2, "size"] == 4096
    assert ev.loc[3, "io_cat"] == IOCategory.METADATA.value and pd.isna(ev.loc[3, "size"])
    assert ev.loc[0, "io_cat"] == IOCategory.OTHER.value
    assert ev.loc[3, "time"] == 0.5
    assert ev.loc[4, "time_start"] == 11 * S and ev.loc[4, "time_end"] == 13 * S


def test_size_sum_takes_precedence():
    rec = pd.DataFrame([dict(name="NPZReader.read", cat="reader", pid=1, tid=2, ts=0, dur=10, size_sum=512, ret=7)])
    assert DFTracerAnalyzer.events_from_records(rec).loc[0, "size"] == 512


def test_epoch_views_from_events():
    # a plain preset dataclass is accepted (no Hydra config needed)
    an = DFTracerAnalyzer(AnalyzerPresetConfigDLIO(), checkpoint=False, time_granularity=5, time_sliced=True,
                          assign_epochs=True)
    res = an.analyze_events(DFTracerAnalyzer.events_from_records(records()),
                            view_types=["epoch", "proc_name", "time_range"])
    flat = res.flat_views[("epoch",)]
    assert list(flat.index) == [1, 2]
    assert flat["posix_read_size_sum"].tolist() == [4096, 8192]
    assert flat["posix_read_time_sum"].tolist() == [1.0, 2.0]
    assert flat.loc[1, "posix_metadata_time_sum"] == 0.5
    assert flat["reader_posix_read_count_sum"].tolist() == [1, 1]
    assert flat.loc[2, "checkpoint_posix_write_size_sum"] == 100
    assert pd.isna(flat.loc[1, "checkpoint_posix_write_size_sum"])


def test_native_path_refuses_epoch_views():
    an = DFTracerAnalyzer(AnalyzerPresetConfigDLIO(), checkpoint=False, time_granularity=5)
    with pytest.raises(ValueError, match="analyze_events"):
        an._compute_high_level_metrics(None, ["epoch", "proc_name"], "128MB")


def test_time_slicing_keeps_remainders_with_integer_granularity():
    df = pd.DataFrame(dict(time=[0.5, 7.0], time_start=[0, 0], count=[1, 1], size=[10.0, 20.0]))
    out = split_duration_records_vectorized(df, time_granularity=5, time_resolution=1e6)
    assert out["time"].tolist() == [0.5, 5.0, 2.0]
    assert np.isclose(out["size"].sum(), 30.0)


def test_epochs_keyed_by_host_and_pid():
    # two hosts whose processes share pid 1: each has ONE epoch, not epochs 1 and 2
    rows = []
    for h, hh in (("h0", "10"), ("h1", "11")):
        host = dict(host_name=h, host_hash=hh)
        rows += [
            dict(name="DLIOBenchmark._train", cat="dlio_benchmark", pid=1, tid=1, ts=0 * S, dur=10 * S, **host),
            dict(name="read", cat="POSIX", pid=1, tid=1, ts=1 * S, dur=1 * S, ret=4096, file_name="/x/data/f1", **host),
        ]
    an = DFTracerAnalyzer(AnalyzerPresetConfigDLIO(), checkpoint=False, time_granularity=5, time_sliced=True,
                          assign_epochs=True)
    res = an.analyze_events(DFTracerAnalyzer.events_from_records(pd.DataFrame(rows)),
                            view_types=["epoch", "proc_name", "time_range"])
    flat = res.flat_views[("epoch",)]
    assert list(flat.index) == [1]
    assert flat.loc[1, "posix_read_size_sum"] == 8192


def test_epoch_without_host_matches_on_pid():
    rows = [
        dict(name="DLIOBenchmark._train", cat="dlio_benchmark", pid=1, tid=1, ts=0 * S, dur=10 * S),
        dict(name="read", cat="POSIX", pid=1, tid=1, ts=1 * S, dur=1 * S, ret=4096, file_name="/x/data/f1",
             host_name="h0", host_hash="10"),
    ]
    an = DFTracerAnalyzer(AnalyzerPresetConfigDLIO(), checkpoint=False, time_granularity=5, time_sliced=True,
                          assign_epochs=True)
    res = an.analyze_events(DFTracerAnalyzer.events_from_records(pd.DataFrame(rows)),
                            view_types=["epoch", "proc_name", "time_range"])
    assert res.flat_views[("epoch",)].loc[1, "posix_read_size_sum"] == 4096
