"""The typed read of the aggregation index, mapped to the DFAnalyzer frames."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, TypedDict

import structlog
from dftracer.utils import DataFrame, Series
from dftracer.utils import col as column
from dftracer.utils.trace import IndexRecords

from ..analysis_utils import floor_divide, frame_nbytes
from ..cluster import gather_within_budget
from .index import CALL_COUNT_ARGS
from .rules import drop_matching_files

if TYPE_CHECKING:
    from dask.distributed import Future

    from .index import TraceRun


_VIEW_METRIC_AGGS = (
    "count",
    "sum:dur",
    "sum:size",
    "sumsq:dur",
    "sumsq:size",
    "min:dur",
    "max:dur",
    "min:size",
    "max:size",
    "min:ts",
    "max:te",  # te = ts + dur, so max:te is the group's end time
)


# file_path is the full path; the library's file_name is the basename, and the POSIX category
# rules match path substrings such as "/data".
_TYPED_GROUP_KEYS = (
    "cat",
    "name",
    "pid",
    "tid",
    "fhash",
    "hhash",
    "file_path",
    "host_name",
    "io_cat",
)
_TYPED_AGGS = _VIEW_METRIC_AGGS + ("min:offset", "max:offset")

CALL_COUNT_KEYS = tuple(f"arg:{arg}" for arg in CALL_COUNT_ARGS)
"""The group keys that `split_records` needs in an index records read."""
_METRIC_PREFIXES = ("sum_", "sumsq_", "min_", "max_")

logger = structlog.get_logger()


def typed_group_keys(file_buckets: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Group keys for the typed read.

    With no `file_buckets` this is the per-file grain. Given substrings,
    `file_path` folds to whichever one it contains (and the redundant `fhash`
    key drops out), which collapses per-file rows while leaving the caller's
    file-name substring rules matchable on the folded row.
    """
    if not file_buckets:
        return _TYPED_GROUP_KEYS
    args = ", ".join("'{}'".format(b.replace("'", "")) for b in file_buckets)
    return tuple(f"bucket(file_path, {args})" if k == "file_path" else k for k in _TYPED_GROUP_KEYS if k != "fhash")


@dataclass(frozen=True)
class ReadSettings:
    """How `read_frames` groups, buckets and filters the index records.

    `group_keys` is the per-file grain by default; pass `typed_group_keys(...)`
    to fold files. Rows of files matching `drop_file_patterns` are dropped on
    the workers. `profile_columns` maps each profile column to its dtype name.
    """

    time_granularity: float = 1.0
    time_resolution: float = 1e6
    profile_time_granularity: float = 1.0
    profile_columns: Mapping[str, str] = field(default_factory=dict)
    group_keys: tuple[str, ...] = _TYPED_GROUP_KEYS
    drop_file_patterns: tuple[str, ...] = ()


def _nulls(n: int, dtype: str) -> Series:
    return Series([None] * n, dtype=dtype)


def join_proc_name(host: Series, pid: Series, tid: Series) -> Series:
    """``app#<host>#<pid>#<tid>`` per row."""
    prefix = Series(["app"] * len(host), dtype="string")
    return prefix.str.cat(host, sep="#").str.cat(pid.astype("string"), sep="#").str.cat(tid.astype("string"), sep="#")


def proc_names(df: DataFrame, host_hash: str) -> Series:
    """The proc name of each row; the host is `host_name`, else the column `host_hash`, else ``unknown``.

    An empty host name counts as missing, as in the pandas read path.
    """
    n = df.num_rows
    host = df["host_name"].astype("string") if "host_name" in df.columns else _nulls(n, "string")
    if host_hash in df.columns:
        host = host.mask(host.fillna("") == "", df[host_hash].astype("string"))
    return join_proc_name(host.fillna("unknown").replace("", "unknown"), df["pid"], df["tid"])


def compose_proc_name(df: DataFrame) -> Series:
    """The proc name of each event row, from `host_name` or the event host hash `hhash`."""
    return proc_names(df, "hhash")


def merge_profiles(df: DataFrame) -> DataFrame:
    """The profile rows of an index read with one row per group key, whatever their `CALL_COUNT_KEYS`.

    Counts and sums add up. A sum of squares is null when any row lacks it: the row
    then holds only the totals of several calls, and the sum of the others would be too low.
    """
    metrics = [c for c in df.columns if c == "count" or c.startswith(_METRIC_PREFIXES)]
    keys = [c for c in df.columns if c not in metrics and c not in CALL_COUNT_ARGS]
    squares = [c for c in metrics if c.startswith("sumsq_")]
    aggs = {c: getattr(column(c), c[:3] if c.startswith(("min_", "max_")) else "sum")() for c in metrics}
    aggs.update({f"__known_{c}": column(c).count() for c in squares})
    aggs["__rows"] = column("count").count()
    out = df.group_by(keys, dropna=False).agg(**aggs)
    out = out.with_columns(**{c: out[c].where(out[f"__known_{c}"] == out["__rows"]) for c in squares})
    return out.select(*keys, *metrics)


def _is_aggregated(events: DataFrame) -> Series:
    """True for each row of `IndexRecords.regular` with a call count. A complete event has none."""
    found = Series([False] * events.num_rows, dtype="bool")
    for arg in CALL_COUNT_ARGS:
        if arg in events.columns:
            found = found | (events[arg].fillna("") != "")
    return found


def _has_uncounted_records(records: IndexRecords) -> bool:
    """Whether the read has aggregated records and none of them has a call count.

    `split_records` takes such a record for an event. It cannot be seen here when
    other aggregated records of the same read do have a call count.
    """
    return records.has_producer_aggregates and not _is_aggregated(records.regular).any()


def split_records(records: IndexRecords) -> tuple[DataFrame, DataFrame | None]:
    """The complete events of a read grouped by `CALL_COUNT_KEYS`, and its profiles or None.

    The profiles are DFTracer's aggregated records (``ph=3``), which the index returns
    in one family with the events, and the profile counters (``ph=2``).
    """
    events, counters = records.regular, records.aggregated
    parts = [counters] if counters.num_rows else []
    call_counts = [arg for arg in CALL_COUNT_ARGS if arg in events.columns]
    if call_counts:
        is_aggregated = _is_aggregated(events)
        aggregated = events.filter(is_aggregated)
        events = events.filter(~is_aggregated).drop(columns=call_counts)
        if aggregated.num_rows:
            parts.append(aggregated)
    profiles = concat_frames(parts)
    return events, None if profiles is None else merge_profiles(profiles)


def _typed_event_frame(
    df: DataFrame,
    time_resolution: float,
    bucket_us: int = 0,
    is_profile: bool = False,
) -> DataFrame | None:
    """Map one collect_index_records table (regular or aggregated) to the dfanalyzer
    event/profile schema, scaling durations by `time_resolution`. None when empty.

    Time columns stay absolute: time_range is the bucket index time_bucket//bucket_us;
    events keep their precise (ts, te) span, while profile rows align to the bucket
    grid (start = bucket, end = start + bucket_us). The client makes them relative."""
    if "count" not in df.columns or df.num_rows == 0:
        return None
    n = df.num_rows
    out = DataFrame.from_dict({"cat": df["cat"].str.lower() if "cat" in df.columns else Series([""] * n)})
    out["func_name"] = df["name"] if "name" in df.columns else _nulls(n, "string")
    for c in ("pid", "tid", "io_cat"):
        if c in df.columns:
            out[c] = df[c].astype("int64")
    # An unresolved name stays empty, not null: the string steps downstream are not null-safe.
    # Later stages expect file_name and file_hash even when the read folds them away.
    if "file_path" in df.columns:
        out["file_name"] = df["file_path"].astype("string").fillna("")
    else:
        out["file_name"] = Series([""] * n, dtype="string")
    if "host_name" in df.columns:
        out["host_name"] = df["host_name"].astype("string").fillna("")
    if "fhash" in df.columns:
        out["file_hash"] = df["fhash"].astype("string")
    else:
        out["file_hash"] = Series([""] * n, dtype="string")
    if "hhash" in df.columns:
        out["host_hash"] = df["hhash"].astype("string")
    if "pid" in df.columns and "tid" in df.columns:
        out["proc_name"] = compose_proc_name(df)
    for c in df.columns:
        if c.startswith("arg_"):
            out[c[len("arg_") :]] = df[c]
    tr = float(time_resolution)
    out["count"] = df["count"].astype("int64")
    out["time"] = df["sum_dur"].astype("float64") / tr
    out["size"] = df["sum_size"].astype("int64")
    out["time_sq"] = df["sumsq_dur"].astype("float64") / (tr * tr)
    # float64, because an int64 sum of squared sizes overflows for large transfers.
    out["size_sq"] = df["sumsq_size"].astype("float64")
    out["time_min"] = df["min_dur"].astype("float64") / tr
    out["time_max"] = df["max_dur"].astype("float64") / tr
    out["size_min"] = df["min_size"].astype("int64")
    out["size_max"] = df["max_size"].astype("int64")
    # Seeded from the group total; the HLM takes their min and max across keys.
    out["time_call_min"] = out["time"]
    out["time_call_max"] = out["time"]
    out["size_call_min"] = out["size"]
    out["size_call_max"] = out["size"]
    if "min_offset" in df.columns:
        out["offset_min"] = df["min_offset"].astype("int64")
        out["offset_max"] = df["max_offset"].astype("int64")
    out["acc_pat"] = 0
    out["file_nunique"] = 0
    # UINT64 times are cast before any subtraction, which would wrap below zero.
    if "time_bucket" in df.columns:
        bucket = df["time_bucket"].astype("int64")
        out["time_bucket"] = bucket
        out["time_range"] = floor_divide(bucket, bucket_us) if bucket_us else Series([0] * n)
        if is_profile:
            out["time_start"] = bucket
            out["time_end"] = bucket + int(bucket_us)
        else:
            out["time_start"] = df["min_ts"].astype("int64")
            out["time_end"] = df["max_te"].astype("int64")
    else:
        out["time_range"] = 0
        out["time_start"] = df["min_ts"].astype("int64")
        out["time_end"] = df["max_te"].astype("int64")
    return out


class WorkerFrames(TypedDict):
    """What one worker reads: its frames, and whether it has aggregated records without a call count."""

    events: DataFrame | None
    profiles: DataFrame | None
    system: DataFrame | None
    uncounted_records: bool


def _records_to_frames(
    records: IndexRecords,
    time_resolution: float,
    bucket_us: int,
    drop_file_patterns: tuple[str, ...],
) -> WorkerFrames:
    """The frames of one worker. The profiles keep the columns of the index until
    `_build_read_frames` has merged them with those of the other workers."""
    regular, profiles = split_records(records)
    events = _typed_event_frame(regular, time_resolution, bucket_us, False)
    if events is not None:
        events = drop_matching_files(events, drop_file_patterns)
    return {
        "events": events if events is not None and events.num_rows else None,
        "profiles": profiles,
        "system": records.counters if records.counters.num_rows else None,
        "uncounted_records": _has_uncounted_records(records),
    }


class ReadFrames(TypedDict):
    """Decoded read-path frames: traces (always present), profiles/system (or
    None), and the origins the caller needs to build a ReadTraceResult."""

    traces: DataFrame
    profiles: DataFrame | None
    system: DataFrame | None
    time_origin: int | None
    system_time_origin: int | None


def concat_frames(frames: list[DataFrame]) -> DataFrame | None:
    """The frames stacked in order; columns missing from a part are null."""
    if not frames:
        return None
    first, rest = frames[0], frames[1:]
    if not rest:
        return first
    how = "vertical" if all(f.columns == first.columns for f in rest) else "diagonal"
    return first.concat(*rest, how=how)


def _build_read_frames(
    results: list[WorkerFrames],
    profile_output_columns: Mapping[str, str],
    time_granularity: float,
    time_resolution: float,
    profile_time_granularity: float,
) -> ReadFrames:
    """Join per-shard ``{events, profiles, system}`` frames (from the View typed
    read) into the dfanalyzer frames.

    The View emits absolute time; the returned frames are relativized to the
    global minimum ``time_bucket`` (``time_origin``), keeping values small for
    the checkpoint round-trip. ``traces`` is a typed-empty frame when there are
    no events, so downstream arithmetic works.
    """

    def _parts(key: str) -> list[DataFrame]:
        return [r[key] for r in results if r and r.get(key) is not None and r[key].num_rows]

    if any(r and r.get("uncounted_records") for r in results):
        logger.warning(
            "Aggregated records without a call count: the raw stats count them as events, the views leave them out",
            expected_args=CALL_COUNT_ARGS,
        )

    bucket_us = int(time_granularity * time_resolution)
    events = concat_frames(_parts("events"))
    raw_prof = concat_frames(_parts("profiles"))
    if raw_prof is not None:
        # The workers shard by all group keys, so the call counts of one profile key can be on several.
        raw_prof = _typed_event_frame(merge_profiles(raw_prof), time_resolution, bucket_us, True)

    buckets = [int(f["time_bucket"].min()) for f in (events, raw_prof) if f is not None and "time_bucket" in f.columns]
    origin = min(buckets) if buckets else None

    def _relativize(f: DataFrame) -> None:
        if origin is None:
            return
        f["time_start"] = f["time_start"] - origin
        f["time_end"] = f["time_end"] - origin
        if bucket_us and "time_bucket" in f.columns:
            f["time_range"] = floor_divide(f["time_bucket"] - origin, bucket_us)

    if events is not None:
        _relativize(events)
        traces = events
    else:
        traces = DataFrame.from_dict({c: Series([], dtype=dt) for c, dt in profile_output_columns.items()})

    profiles: DataFrame | None = None
    if raw_prof is not None:
        _relativize(raw_prof)
        window = int(profile_time_granularity * time_resolution)
        raw_prof = raw_prof.drop(columns=["time_end"])
        profiles = _coerce_profile_dtypes(raw_prof, profile_output_columns, profile_window=window)

    system = concat_frames(_parts("system"))
    sys_origin: int | None = None
    if system is not None:
        system["ts"] = system["time_bucket"].astype("int64")
        sys_origin = int(system["ts"].min())

    return {
        "traces": traces,
        "profiles": profiles,
        "system": system,
        "time_origin": origin,
        "system_time_origin": sys_origin,
    }


def _coerce_profile_dtypes(
    df: DataFrame,
    output_columns: Mapping[str, str],
    profile_window: float | None = None,
) -> DataFrame:
    """Normalize C++ aggregator profile output to the `output_columns` schema.

    `output_columns` maps column name -> dtype name. When `profile_window` is
    given, `time_end` is derived as `time_start + profile_window`.
    """
    if df.num_rows == 0:
        return df
    df = df.copy()
    for col, dtype in output_columns.items():
        if col not in df.columns:
            df[col] = _nulls(df.num_rows, dtype)
        elif dtype == "string":
            df[col] = df[col].astype("string").replace("", None)
        else:
            df[col] = df[col].astype(dtype)
    # The index gives 0 for a profile with no transfer size, which would skew the bandwidth.
    for col in ("size", "size_min", "size_max"):
        if col in df.columns:
            df[col] = df[col].replace(0, None)
    if profile_window is not None:
        df["time_end"] = df["time_start"] + int(profile_window)
    return df


def submit_typed_read(run: TraceRun, settings: ReadSettings) -> list[Future[WorkerFrames]]:
    """The read as one ungathered future per worker of `run`.

    The aggregation tier is index-wide, so each worker reads a disjoint shard
    range of it over all files and returns ``{events, profiles, system}`` as
    frames (or None) with absolute time. Per-shard progress is published under the
    "Reading traces" phase for a `ProgressAggregator`.
    """
    bucket_us = int(settings.time_granularity * settings.time_resolution)
    view = run.viewer().group_by(*settings.group_keys, *CALL_COUNT_KEYS).time_bucket(bucket_us).agg(*_TYPED_AGGS)
    to_frames = partial(
        _records_to_frames,
        time_resolution=settings.time_resolution,
        bucket_us=bucket_us,
        drop_file_patterns=settings.drop_file_patterns,
    )
    # Only Dask workers publish progress. Asking for it in process would load `distributed` for nothing.
    progress = "Reading traces" if getattr(run.client, "is_distributed", True) else None
    return view.index_record_futures(to_frames, progress, native=True)


def _frames_nbytes(results: list[WorkerFrames]) -> int:
    return sum(frame_nbytes(f) for r in results if r for f in r.values() if isinstance(f, DataFrame))


def _on_disk_bytes(files: tuple[str, ...]) -> int:
    total = 0
    for path in files:
        try:
            total += os.path.getsize(path)
        except OSError:
            pass
    return total


def read_frames(run: TraceRun, settings: ReadSettings) -> ReadFrames:
    """Read the index of `run` into the DFAnalyzer frames, on the client of `run`.

    On an auto client the read runs in process when its result fits the
    budget, and again on a new cluster when it does not.
    """
    results = gather_within_budget(
        run.client, lambda: submit_typed_read(run, settings), lambda: _on_disk_bytes(run.files), _frames_nbytes
    )
    return _build_read_frames(
        results,
        settings.profile_columns,
        settings.time_granularity,
        settings.time_resolution,
        settings.profile_time_granularity,
    )
