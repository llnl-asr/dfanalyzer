"""The feature row of a run: configuration, interval metrics and layer summaries.

One row per traced run, built from the run directory (DFTracer traces plus `run.json`, see
runconfig.py):

  config_*   the run's configuration: dataset, loader, batch, checkpointing, storage tier, framework
  im_*       interval metrics of the steady epochs (metrics.py)
  ls_*       per-layer I/O summaries through DFAnalyzer (layer_summary.py)
  ds_demand_over_supply
             bytes the job asks for per second of compute over the POSIX read bandwidth it got

Missing values stay NaN: a run without checkpoints has no checkpoint layer, a TensorFlow run has no
loader-worker events, and so on. The model handles them as missing.
"""
import math

import numpy as np

from .layer_summary import epoch_means, epoch_view, run_events, summarize
from .metrics import analyze_run, find_shards, run_row
from .runconfig import FORMATS, load_run, run_tier

CONFIG_COLUMNS = (
    [f"config_dataset_format_{f}" for f in FORMATS]
    + ["config_dataset_num_files_train", "config_num_nodes", "config_num_processes", "config_reader_read_threads",
       "config_dataset_num_samples_per_file", "config_dataset_record_length_bytes", "config_reader_transfer_size",
       "config_workers", "config_prefetch", "config_batch_size", "config_ckpt_every_steps", "config_ckpt_every_epochs",
       "config_ckpt_location_tier", "config_computation_time", "config_epochs", "config_framework",
       "config_dataset_bytes_per_node"]
)
_MED_MAX = ["E", "E_posix", "E_decode", "E_loader", "E_ckpt", "E_idle", "E_other", "S", "B_posix", "S_cpu"]
INTERVAL_COLUMNS = (
    [f"im_{m}_{s}" for m in _MED_MAX for s in ("med", "max")]
    + ["im_spread", "im_exposure_per_step_s_med", "im_exposure_per_step_s_max", "im_compute_per_step_s_med",
       "im_read_time_per_sample_s_med", "im_read_time_per_sample_s_max", "im_exposure_ratio_med", "im_exposure_ratio_max",
       "im_read_ratio_med", "im_read_ratio_max", "im_loader_events_traced", "im_reader_events_traced",
       "im_steady_single_epoch"]
)
LAYER_COLUMNS = (
    [f"ls_posix_read_{c}" for c in ("bytes", "ops", "lat_mean_s", "bw_mean", "time_share", "op_bytes_mean")]
    + [f"ls_posix_write_{c}" for c in ("bytes", "ops", "lat_mean_s", "bw_mean", "time_share", "op_bytes_mean")]
    + ["ls_posix_meta_ops", "ls_posix_meta_lat_mean_s", "ls_posix_meta_time_share", "ls_posix_meta_per_read_op",
       "ls_reader_events", "ls_reader_read_lat_mean_s", "ls_reader_sample_count", "ls_reader_sample_lat_mean_s",
       "ls_reader_sample_time_share", "ls_reader_preprocess_lat_mean_s", "ls_reader_preprocess_time_share"]
    + [f"ls_checkpoint_{c}" for c in ("bytes", "ops", "lat_mean_s", "bw_mean", "time_share", "op_bytes_mean")]
)
FEATURE_COLUMNS = CONFIG_COLUMNS + INTERVAL_COLUMNS + LAYER_COLUMNS + ["ds_demand_over_supply"]
CATEGORICAL = ["config_ckpt_location_tier", "config_framework"]
NAN = float("nan")


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return NAN
    return x


def config_features(run, nodes=None, ranks=None):
    """config_* columns from a run description (runconfig.load_run). `nodes` and `ranks` counted
    from the trace are used when run.json does not give them."""
    fmt = run.get("dataset.format")
    out = {f"config_dataset_format_{f}": (int(fmt == f) if fmt is not None else NAN) for f in FORMATS}
    n_nodes = _num(run.get("nodes", nodes))
    out.update(
        config_dataset_num_files_train=_num(run.get("dataset.num_files_train")),
        config_num_nodes=n_nodes,
        config_num_processes=_num(run.get("ranks", ranks)),
        config_reader_read_threads=_num(run.get("read_threads", run.get("workers"))),
        config_dataset_num_samples_per_file=_num(run.get("dataset.num_samples_per_file")),
        config_dataset_record_length_bytes=_num(run.get("dataset.record_length_bytes")),
        config_reader_transfer_size=_num(run.get("dataset.transfer_size")),
        config_workers=_num(run.get("workers")),
        config_prefetch=_num(run.get("prefetch")),
        config_batch_size=_num(run.get("batch_size")),
        config_ckpt_every_steps=_num(run.get("checkpoint.every_steps")),
        config_ckpt_every_epochs=_num(run.get("checkpoint.every_epochs")),
        config_ckpt_location_tier=run_tier(run),
        config_computation_time=_num(run.get("computation_time")),
        config_epochs=_num(run.get("epochs")),
        config_framework=run.get("framework"),
    )
    size = (out["config_dataset_num_files_train"] * out["config_dataset_num_samples_per_file"]
            * out["config_dataset_record_length_bytes"])
    out["config_dataset_bytes_per_node"] = size / n_nodes if n_nodes and not math.isnan(n_nodes) else NAN
    return out


def interval_features(row):
    """im_* columns from a metrics.run_row() row."""
    return {c: _num(row.get(c[3:])) for c in INTERVAL_COLUMNS}


def demand_over_supply(f):
    """Bytes per second of compute that the ranks of one node ask for, over the POSIX read bandwidth."""
    x = lambda c: np.float64(f[c])
    with np.errstate(divide="ignore", invalid="ignore"):
        demand = (x("config_batch_size") * x("config_dataset_record_length_bytes")
                  * (x("config_num_processes") / x("config_num_nodes")) / x("im_compute_per_step_s_med"))
        ratio = demand / x("ls_posix_read_bw_mean")
    return float(ratio) if np.isfinite(ratio) else NAN


def feature_row(run_dir, processes=1, trace_dir=None, index_dir=None):
    """The feature row of the run in `run_dir`: a dict over FEATURE_COLUMNS, plus `n_epochs` and
    `epoch_time_s` (the mean steady epoch time) for reporting. The traces are read from `trace_dir`
    (default: `run_dir`); `index_dir` holds the trace reader's indexes when the traces are read-only."""
    run = load_run(run_dir)
    trace_dir = trace_dir or run_dir
    w = _num(run.get("workers"))
    workers = 0 if math.isnan(w) else int(w)
    batch = _num(run.get("batch_size"))
    shards = analyze_run(trace_dir, workers, batch_size=batch, processes=processes,
                         stats_tz=run.get("stats_timezone"), index_dir=index_dir)
    row = run_row(shards, batch_size=batch)
    if row.get("status") != "OK":
        raise ValueError(f"{trace_dir}: no epochs found in the trace")
    events = run_events(trace_dir, run["preset"], processes)
    view = epoch_view(events, run["preset"])
    ls = summarize(epoch_means(view), row["n_ranks"], row["T_s_med"])
    hosts = events["host_name"].dropna().nunique() if "host_name" in events else 0
    f = config_features(run, nodes=hosts or None, ranks=len(find_shards(trace_dir)))
    f.update(interval_features(row))
    f.update({c: _num(ls.get(c)) for c in LAYER_COLUMNS})
    f["ds_demand_over_supply"] = demand_over_supply(f)
    out = {c: f[c] for c in FEATURE_COLUMNS}
    out.update(n_epochs=row["n_epochs_total"], epoch_time_s=row["T_s_med"])
    return out
