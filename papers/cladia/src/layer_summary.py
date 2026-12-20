"""Layer summaries (`ls_*` features): per-layer I/O volume, operation counts, latency and time share.

DFAnalyzer builds the per-epoch view of the run's I/O events (`Analyzer.analyze_events`, epoch,
process and 5 s time-slice views). Cladia averages each epoch's sums over the epochs and derives:

  layer        events                                  features
  posix_read   all POSIX/STDIO reads                   bytes, ops, lat_mean_s, bw_mean, time_share, op_bytes_mean
  posix_write  all POSIX/STDIO writes                  same
  posix_meta   POSIX/STDIO metadata calls (open, stat) ops, lat_mean_s, time_share, per_read_op
  reader       reader events, and POSIX reads of files read_lat_mean_s, events, sample_count,
               under a /data folder                    sample_lat_mean_s, sample_time_share,
                                                       preprocess_lat_mean_s, preprocess_time_share
  checkpoint   POSIX writes of files under a           bytes, ops, lat_mean_s, bw_mean, time_share, op_bytes_mean
               /checkpoint folder

with lat_mean_s = mean over epochs of (time / ops), bw_mean = bytes / (ops * lat_mean_s),
op_bytes_mean = bytes / ops, and time_share = ops * lat_mean_s / (ranks * mean epoch time): the
fraction of the ranks' epoch time spent in the layer. Read bytes and ops are all data operations
minus writes.
"""
import logging
import math
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .events import read_io_events, resolve_names
from .metrics import find_shards

VIEW_TYPES = ["epoch", "proc_name", "time_range"]
# (time, count) column prefixes in DFAnalyzer's epoch view whose time per operation Cladia uses
LATENCY = {
    "posix_read": "posix_read",
    "posix_write": "posix_write",
    "posix_metadata": "posix_metadata",
    "reader_posix_read": "reader_posix_read",
    "reader_sample": "reader_sample",
    "reader_preprocess": "reader_preprocess",
    "checkpoint_posix_write": "checkpoint_posix_write",
}
SUMS = ["posix_data_size_sum", "posix_data_count_sum", "posix_write_size_sum", "posix_write_count_sum",
        "posix_metadata_count_sum", "reader_count_sum", "reader_sample_count_sum", "reader_preprocess_count_sum",
        "checkpoint_posix_write_size_sum", "checkpoint_posix_write_count_sum"]


def _preset(name):
    from dftracer.analyzer.config import AnalyzerPresetConfigAI, AnalyzerPresetConfigDLIO

    return {"dlio": AnalyzerPresetConfigDLIO, "ai": AnalyzerPresetConfigAI}[name]()


def _read_job(job):
    path, preset = job
    try:
        return read_io_events(path, preset)
    except Exception as e:  # report the shard; some native errors cannot be pickled
        raise RuntimeError(f"{path}: {type(e).__name__}: {e}") from None


def run_events(trace_dir, preset, processes=1):
    """The run's I/O events in DFAnalyzer's event schema, with paths and hosts resolved over all shards."""
    from dftracer.analyzer.dftracer import DFTracerAnalyzer

    jobs = [(str(shard), preset) for shard, _ in find_shards(trace_dir)]
    if not jobs:
        raise FileNotFoundError(f"no trace shards in {trace_dir}")
    if processes > 1:
        with Pool(min(processes, len(jobs))) as pool:
            parts = pool.map(_read_job, jobs, chunksize=1)
    else:
        parts = [_read_job(j) for j in jobs]
    files, hosts = {}, {}
    for _, f, h, _ in parts:
        files.update(f)
        hosts.update(h)
    tmin = min(t for *_, t in parts if t is not None)
    records = pd.concat([r for r, *_ in parts], ignore_index=True)
    records = resolve_names(records, files, hosts)
    return DFTracerAnalyzer.events_from_records(records, time_origin=tmin)


def epoch_view(events, preset):
    """DFAnalyzer's per-epoch flat view of the events (one row per epoch)."""
    from dftracer.analyzer.dftracer import DFTracerAnalyzer

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        analyzer = DFTracerAnalyzer(_preset(preset), checkpoint=False, time_granularity=5, time_sliced=True,
                                    assign_epochs=True)
        result = analyzer.analyze_events(events, view_types=VIEW_TYPES)
    return result.flat_views[("epoch",)]


def epoch_means(view):
    """Mean over epochs of the summed columns and of each layer's time per operation."""
    num = lambda c: pd.to_numeric(view[c], errors="coerce").astype(float) if c in view else pd.Series(np.nan, index=view.index)
    out = {c: num(c).mean() for c in SUMS}
    for key, prefix in LATENCY.items():
        t, n = num(f"{prefix}_time_sum"), num(f"{prefix}_count_sum")
        out[f"{key}_latency_per_op"] = (t / n.where(n > 0)).replace([np.inf, -np.inf], np.nan).mean()
    return out


def summarize(m, n_ranks, epoch_time_s):
    """The `ls_*` features from the epoch means `m`, the number of ranks and the mean epoch time (s)."""
    g = lambda k: float(m[k]) if k in m and pd.notna(m[k]) else np.nan
    nz = lambda x: 0.0 if math.isnan(x) else x
    ok = lambda *xs: not any(math.isnan(x) for x in xs)
    denom = n_ranks * epoch_time_s if (pd.notna(n_ranks) and pd.notna(epoch_time_s) and n_ranks > 0 and epoch_time_s > 0) else np.nan
    share = lambda ops, lat: ops * lat / denom if ok(ops, lat, denom) else np.nan
    bw = lambda b, o, l: b / (o * l) if ok(b, o, l) and b > 0 and o > 0 and l > 0 else np.nan
    out = {}

    def layer(name, bytes_, ops, lat):
        out[f"ls_{name}_bytes"] = bytes_
        out[f"ls_{name}_ops"] = ops
        out[f"ls_{name}_lat_mean_s"] = lat
        out[f"ls_{name}_bw_mean"] = bw(bytes_, ops, lat)
        out[f"ls_{name}_time_share"] = share(ops, lat)
        out[f"ls_{name}_op_bytes_mean"] = bytes_ / ops if ok(bytes_, ops) and ops != 0 else np.nan

    w_b, w_n = g("posix_write_size_sum"), g("posix_write_count_sum")
    layer("posix_read", g("posix_data_size_sum") - nz(w_b), g("posix_data_count_sum") - nz(w_n),
          g("posix_read_latency_per_op"))
    layer("posix_write", w_b, w_n, g("posix_write_latency_per_op"))
    m_n, m_lat = g("posix_metadata_count_sum"), g("posix_metadata_latency_per_op")
    read_ops = out["ls_posix_read_ops"]
    out["ls_posix_meta_ops"] = m_n
    out["ls_posix_meta_lat_mean_s"] = m_lat
    out["ls_posix_meta_time_share"] = share(m_n, m_lat)
    out["ls_posix_meta_per_read_op"] = m_n / read_ops if ok(m_n, read_ops) and read_ops != 0 else np.nan
    out["ls_reader_events"] = g("reader_count_sum")
    out["ls_reader_read_lat_mean_s"] = g("reader_posix_read_latency_per_op")
    out["ls_reader_sample_count"] = g("reader_sample_count_sum")
    out["ls_reader_sample_lat_mean_s"] = g("reader_sample_latency_per_op")
    out["ls_reader_sample_time_share"] = share(out["ls_reader_sample_count"], out["ls_reader_sample_lat_mean_s"])
    out["ls_reader_preprocess_lat_mean_s"] = g("reader_preprocess_latency_per_op")
    out["ls_reader_preprocess_time_share"] = share(g("reader_preprocess_count_sum"), g("reader_preprocess_latency_per_op"))
    layer("checkpoint", g("checkpoint_posix_write_size_sum"), g("checkpoint_posix_write_count_sum"),
          g("checkpoint_posix_write_latency_per_op"))
    return out


def layer_summary(trace_dir, preset, n_ranks, epoch_time_s, processes=1):
    """Read a run's traces and return (ls_* features, DFAnalyzer's epoch view)."""
    logging.getLogger("distributed").setLevel(logging.ERROR)
    view = epoch_view(run_events(trace_dir, preset, processes), preset)
    return summarize(epoch_means(view), n_ranks, epoch_time_s), view
