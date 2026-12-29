"""`TraceIndex.resolve` reads only the file system; `ensure` builds the index."""

import os
import pathlib

import pandas as pd
import pytest
from dftracer.analyzer.traces.index import TraceIndex

from .test_file_grain import _write_trace

pytestmark = [pytest.mark.smoke, pytest.mark.full]

TRACE_NAME = "dftracer-dlio"


@pytest.fixture
def dask_cluster():
    from dask.distributed import LocalCluster

    cluster = LocalCluster(processes=False, protocol="tcp", worker_class="distributed.nanny.Nanny")
    yield cluster
    cluster.close()


def test_resolve_writes_no_index(trace_copy):
    trace_path = trace_copy(TRACE_NAME)
    index = TraceIndex.resolve(trace_path, None)
    assert index.files == trace_path
    assert index.index_dir == os.path.join(trace_path, ".dftindex")
    assert not os.path.exists(index.index_dir)


def test_resolve_glob_lists_files_beside_the_index(trace_copy):
    trace_path = trace_copy(TRACE_NAME)
    index = TraceIndex.resolve(os.path.join(trace_path, "*.pfw.gz"), None)
    assert index.files and all(f.endswith(".pfw.gz") for f in index.files)
    assert index.index_dir == os.path.join(trace_path, ".dftindex")
    assert not os.path.exists(index.index_dir)


def test_ensure_builds_the_index(trace_copy):
    trace_path = trace_copy(TRACE_NAME)
    index = TraceIndex.resolve(trace_path, None)
    index.ensure(time_interval_ms=5000.0)
    assert os.path.isdir(index.index_dir)


def test_index_in_process_finishes_an_interrupted_merge(tmp_path, trace_copy, monkeypatch):
    """Only the distributed build merges the shards that `shards.json` names."""
    calls = []
    target = "dftracer.analyzer.traces.index.build_index_distributed"
    monkeypatch.setattr(target, lambda *args, **kwargs: calls.append(kwargs["client"]))
    index = TraceIndex.resolve(trace_copy("dftracer-posix"), None)
    index.ensure(time_interval_ms=1000.0)
    assert calls == []
    pathlib.Path(index.index_dir, "shards.json").write_text("{}")
    index.ensure(time_interval_ms=1000.0)
    assert calls == [None]


def test_trace_files_lists_only_what_the_indexer_reads(tmp_path):
    (tmp_path / "a.pfw.gz").write_bytes(b"")
    (tmp_path / "b.pfw").write_text("")
    index = TraceIndex.resolve(str(tmp_path), None)
    assert index.trace_files() == [str(tmp_path / "a.pfw.gz")]


def test_detect_preset_ignores_plain_pfw_files(tmp_path):
    from dftracer.analyzer.presets import detect_preset

    (tmp_path / "b.pfw").write_text('{"ph":"X","name":"read","cat":"POSIX","pid":1,"tid":1,"ts":1,"dur":1}\n')
    with pytest.raises(FileNotFoundError, match="No matching"):
        detect_preset(str(tmp_path))


def test_a_second_run_with_checkpoints_in_the_trace_dir_reads_only_traces(tmp_path, dask_cluster):
    from dftracer.analyzer import init_analyzer

    trace_path = _write_trace(tmp_path / "traces")

    def run():
        dfa = init_analyzer(
            [
                "preset=auto",
                "analyzer.checkpoint=True",
                f"analyzer.checkpoint_dir={trace_path}",
                "cluster=external",
                "cluster.restart_on_connect=True",
                f"cluster.scheduler_address={dask_cluster.scheduler_address}",
                f"run_dir={tmp_path}",
                f"trace_path={trace_path}",
                "view_types=[time_range]",
            ]
        )
        try:
            result = dfa.analyze_trace()
            return int(result.raw_stats.unique_file_count)
        finally:
            dfa.shutdown()

    first = run()
    assert any(f.endswith(".pfw.gz") and not f.startswith("trace-") for f in os.listdir(trace_path))
    assert run() == first


def _analyze_in_process(trace_path, checkpoint_dir, run_dir, *overrides, preset="posix"):
    """The result of a run with checkpoints and no cluster."""
    from dftracer.analyzer import init_analyzer

    dfa = init_analyzer(
        [
            f"preset={preset}",
            "analyzer.checkpoint=True",
            f"analyzer.checkpoint_dir={checkpoint_dir}",
            "cluster=none",
            f"run_dir={run_dir}",
            f"trace_path={trace_path}",
            *overrides,
        ]
    )
    try:
        return dfa.analyze_trace()
    finally:
        dfa.shutdown()


def test_checkpoints_in_the_trace_dir_keep_the_trace_group_manifest(tmp_path):
    import json

    _write_trace(tmp_path / "traces" / "compact")
    manifest = tmp_path / "traces" / "manifest.json"
    manifest.write_text(json.dumps({"groups": {"compact": "compact"}}))
    before = manifest.read_bytes()
    args = (tmp_path / "traces", tmp_path / "traces", tmp_path, "view_types=[time_range]")
    for _ in range(2):
        assert _analyze_in_process(*args, "analyzer.trace_groups=[compact]").flat_views
        assert manifest.read_bytes() == before


@pytest.mark.parametrize(
    "preset, first, second",
    [
        ("posix", "view_types=[time_range]", "view_types=[time_range,file_name]"),
        ("posix", "analyzer.time_granularity=0.25", "analyzer.time_granularity=0.75"),
        ("dlio", "analyzer.assign_epochs=False", "analyzer.assign_epochs=True"),
    ],
)
def test_a_run_does_not_reuse_the_checkpoints_of_other_settings(tmp_path, trace_copy, preset, first, second):
    trace_path = trace_copy(f"dftracer-{preset}")
    _analyze_in_process(trace_path, tmp_path / "shared", tmp_path, first, preset=preset)
    warm = _analyze_in_process(trace_path, tmp_path / "shared", tmp_path, second, preset=preset).flat_views
    fresh = _analyze_in_process(trace_path, tmp_path / "fresh", tmp_path, second, preset=preset).flat_views
    assert set(warm) == set(fresh)
    for key in fresh:
        warm_view = warm[key].sort_index().to_pandas()
        pd.testing.assert_frame_equal(warm_view, fresh[key].sort_index().to_pandas(), check_dtype=False)


def test_raw_stats_are_not_reused_for_other_view_types(tmp_path):
    """Without file_name the read drops the events of ignored files before the stats."""
    trace_path = _write_trace(tmp_path / "traces")
    _analyze_in_process(trace_path, tmp_path / "shared", tmp_path, "view_types=[time_range]")
    second = "view_types=[time_range,file_name]"
    warm = _analyze_in_process(trace_path, tmp_path / "shared", tmp_path, second).raw_stats
    assert warm == _analyze_in_process(trace_path, tmp_path / "fresh", tmp_path, second).raw_stats
