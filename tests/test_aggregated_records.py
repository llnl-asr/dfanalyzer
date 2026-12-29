"""DFTracer aggregated records (``ph=3``) count as the calls and the time they stand for."""

import gzip
import json

import pytest
from dask.distributed import Client, LocalCluster
from dftracer.analyzer.analyzer import Analyzer
from dftracer.analyzer.cluster import NullClient
from dftracer.analyzer.dftracer import DFTracerAnalyzer
from dftracer.analyzer.traces.hlm import HLMConfig, hlm
from dftracer.analyzer.traces.index import TraceRun, aggregation_config
from dftracer.analyzer.traces.typed_read import ReadSettings, merge_profiles, read_frames
from dftracer.utils import DataFrame
from dftracer.utils.index import Indexer
from structlog.testing import capture_logs

from .test_hybrid_profiles import make_analyzer

pytestmark = [pytest.mark.smoke, pytest.mark.full]

SECOND = 1_000_000


def _event(ph, name, ts, pid=1, **args):
    dur = {"dur": args.pop("event_dur")} if "event_dur" in args else {}
    args = {"hhash": "h1", "fhash": "f1", **args}
    return {"ph": ph, "name": name, "cat": "POSIX", "pid": pid, "tid": pid, "ts": ts, **dur, "args": args}


EVENTS = [
    {"ph": 4, "name": "HH", "cat": "dftracer", "pid": 1, "tid": 1, "args": {"name": "hostA", "value": "h1"}},
    {"ph": 4, "name": "FH", "cat": "dftracer", "pid": 1, "tid": 1, "args": {"name": "/data/f.bin", "value": "f1"}},
    # Two traced writes.
    _event(1, "write", 1 * SECOND, event_dur=40, ret=100),
    _event(1, "write", 1 * SECOND + 50, event_dur=60, ret=300),
    # Three records of one key, the last with the plain values of one call. 7 calls, 70 us, 60 bytes.
    _event(3, "read", 2 * SECOND, dft_cnt=4, dur_sum=40, dur_min=5, dur_max=20, ret_sum=32, ret_min=8, ret_max=8),
    _event(3, "read", 2 * SECOND + 10, dft_cnt=2, dur_sum=23, dur_min=3, dur_max=20, ret_sum=16, ret_min=8, ret_max=8),
    _event(3, "read", 2 * SECOND + 20, dft_cnt=1, dur=7, ret=12),
    # Another process, with calls that move no data. 5 calls, 50 us.
    _event(3, "close", 2 * SECOND, pid=2, dft_cnt=5, dur_sum=50, dur_min=10, dur_max=10),
    # The other name of the call count. 6 calls, 60 us.
    _event(3, "stat", 2 * SECOND, dftu_cnt=6, dur_sum=60, dur_min=10, dur_max=10),
    # The key of the traced writes. 3 calls, 90 us, 24 bytes.
    _event(
        3, "write", 1 * SECOND + 80, dft_cnt=3, dur_sum=90, dur_min=30, dur_max=30, ret_sum=24, ret_min=8, ret_max=8
    ),
]
PROFILES = {"read": (7, 70e-6, 60), "close": (5, 50e-6, None), "stat": (6, 60e-6, None), "write": (3, 90e-6, 24)}


def _write(path, events=EVENTS):
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    return str(path)


@pytest.fixture
def trace(tmp_path):
    (tmp_path / "trace").mkdir()
    return _write(tmp_path / "trace" / "t.pfw.gz")


@pytest.fixture(params=["in_process", "workers"])
def run(request, trace, tmp_path):
    """A read of the trace in this process, or on workers that each read a part of the group keys."""
    index = str(tmp_path / "idx")
    with Indexer(files=[trace], index_dir=index, aggregation_config=aggregation_config(1000)) as indexer:
        indexer.ensure()
    if request.param == "in_process":
        yield TraceRun((trace,), index, NullClient())
        return
    with (
        LocalCluster(n_workers=4, threads_per_worker=1, processes=False, dashboard_address=None) as cluster,
        Client(cluster) as client,
    ):
        yield TraceRun((trace,), index, client)


def _by_func(frame):
    rows = frame.reset_index().select("func_name", "count", "time", "size").to_dicts()
    assert len({r["func_name"] for r in rows}) == len(rows), "one row per key"
    return {r["func_name"]: (r["count"], pytest.approx(r["time"]), r["size"]) for r in rows}


def test_typed_read_gives_the_calls_and_time_of_aggregated_records(run):
    frames = read_frames(run, ReadSettings())
    assert _by_func(frames["traces"]) == {"write": (2, 100e-6, 400)}
    profiles = frames["profiles"]
    assert {f: (c, t, s or None) for f, (c, t, s) in _by_func(profiles).items()} == PROFILES
    rows = {r["func_name"]: r for r in profiles.to_dicts()}
    assert (rows["read"]["time_min"], rows["read"]["time_max"]) == pytest.approx((3e-6, 20e-6))
    assert (rows["read"]["size_min"], rows["read"]["size_max"]) == (8, 12)
    # The records hold only totals, so there is no sum of squares.
    assert rows["read"]["time_sq"] is None


def test_hlm_gives_the_calls_and_time_of_aggregated_records(run):
    views = ["proc_name", "time_range"]
    assert _by_func(hlm(run, views, HLMConfig())) == {"write": (2, 100e-6, 400)}
    profiles = hlm(run, views, HLMConfig(), profiles=True)
    assert _by_func(profiles) == PROFILES
    assert profiles["time_sq"].null_count == profiles.num_rows


def test_analysis_reports_the_calls_and_time_of_aggregated_records(trace, tmp_path, monkeypatch):
    seen = {}
    original = Analyzer._reconcile_hlm

    def spy(self, trace_hlm, profile_hlm, view_types, layer=None):
        seen["profile"] = profile_hlm
        seen["hlm"] = original(self, trace_hlm, profile_hlm, view_types, layer)
        return seen["hlm"]

    monkeypatch.setattr(Analyzer, "_reconcile_hlm", spy)
    analyzer = make_analyzer(tmp_path=tmp_path, time_granularity=1)
    analyzer.dask_client = NullClient()
    analyzer.profile_time_granularity = 1
    result = analyzer.analyze_trace(trace_path=trace, view_types=["proc_name", "time_range"])

    assert _by_func(seen["profile"]) == PROFILES
    # The traced and the aggregated writes share a key and are different calls.
    assert _by_func(seen["hlm"]) == {**PROFILES, "write": (5, 190e-6, 424)}
    assert result.raw_stats.trace_event_count == 2
    assert result.raw_stats.profile_event_count == 21
    # Totals have no spread, so no view may claim one.
    for views in result.flat_views.values():
        assert not [c for c in views.columns if c.endswith("_call_std")]


def _analyze(tmp_path, events):
    (tmp_path / "trace").mkdir()
    analyzer = make_analyzer(tmp_path=tmp_path, time_granularity=1)
    analyzer.dask_client = NullClient()
    analyzer.profile_time_granularity = 1
    trace = _write(tmp_path / "trace" / "t.pfw.gz", events)
    return analyzer.analyze_trace(trace_path=trace, view_types=["proc_name", "time_range"])


def test_views_count_the_traced_and_the_aggregated_calls_of_one_key(tmp_path):
    """The trace of issue #94: one read of 150 us, and 1000 shorter ones in one record."""
    totals = {"dft_cnt": 1000, "dur_sum": 50000, "dur_min": 10, "dur_max": 90}
    sizes = {"ret_sum": 8000, "ret_min": 8, "ret_max": 8}
    result = _analyze(
        tmp_path,
        [
            *EVENTS[:2],
            _event(1, "read", 1 * SECOND, event_dur=150, ret=100),
            _event(3, "read", 1 * SECOND, **totals, **sizes),
        ],
    )
    raw = result.raw_stats
    assert (raw.trace_event_count, raw.profile_event_count) == (1, 1000)
    (layer,) = result.layers
    assert _by_func(result.get_hlm(layer)) == {"read": (1001, 50150e-6, 8100)}


@pytest.mark.parametrize("args, warns", [({}, True), ({"dft_cnt": 4}, False), ({"dftu_cnt": 4}, False)])
def test_a_read_warns_of_aggregated_records_without_a_call_count(tmp_path, args, warns):
    with capture_logs() as logs:
        _analyze(tmp_path, [*EVENTS[:3], _event(3, "read", 2 * SECOND, dur_sum=40, **args)])
    assert any("without a call count" in e["event"] for e in logs) is warns


def test_a_merged_sum_of_squares_is_null_when_a_row_lacks_it():
    rows = {
        "name": ["read", "read", "open", "open"],
        "dft_cnt": ["1", "4", "1", "1"],
        "count": [1, 4, 1, 1],
        "sum_dur": [7, 40, 2, 3],
        "sumsq_dur": [49.0, None, 4.0, 9.0],
        "min_dur": [7, 5, 2, 3],
        "max_dur": [7, 20, 2, 3],
    }
    merged = {r["name"]: r for r in merge_profiles(DataFrame.from_dict(rows)).to_dicts()}
    assert merged["read"] == {
        "name": "read",
        "count": 5,
        "sum_dur": 47,
        "sumsq_dur": None,
        "min_dur": 5,
        "max_dur": 20,
    }
    assert merged["open"] == {"name": "open", "count": 2, "sum_dur": 5, "sumsq_dur": 13.0, "min_dur": 2, "max_dur": 3}


@pytest.mark.parametrize("old", [{}, {"aggregated_records": "calls"}], ids=["no_calls", "calls_dropped_by_reconcile"])
def test_checkpoints_with_older_call_counts_are_not_reused(tmp_path, monkeypatch, old):
    analyzer = make_analyzer(tmp_path=tmp_path, time_granularity=1)
    name = analyzer.get_profile_hlm_checkpoint_name(["time_range"])
    settings = DFTracerAnalyzer._checkpoint_settings(analyzer)
    del settings["aggregated_records"]
    monkeypatch.setattr(DFTracerAnalyzer, "_checkpoint_settings", lambda self: {**settings, **old})
    assert analyzer.get_profile_hlm_checkpoint_name(["time_range"]) != name
