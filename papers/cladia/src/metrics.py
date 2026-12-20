"""Interval unoverlapped-stall metrics: per rank and epoch, then one row per run.

For each rank (one trace shard) and each epoch window W of length T:

* stall = 1 - |C ∩ W| / T, the share of the epoch in which the accelerator does not compute.
* For each layer k in F (batch wait), ITEM (per-sample work), RD (read and decode), RP (POSIX
  reads), CK (checkpoint): act_k = |U_k ∩ W| / T, the share of the epoch in which layer k is
  active, and un_k = |(U_k \\ C) ∩ W| / T, the share in which it is active while nothing computes.
* The stall is split by nesting POSIX ⊂ reader ⊂ loader ⊂ checkpoint: s_posix is the unoverlapped
  share of POSIX reads, s_reader what read and decode add to it, s_loader what per-sample work
  adds, s_ckpt what checkpoints add, and s_idle the rest of the stall.

U_k is the union of layer k's events. With loader workers, RD and RP count only the workers'
events; with none, the loader runs on the main thread and all events count.

`run_row` aggregates the steady epochs (epoch >= 2) of every rank: the mean per rank, then the
median and the maximum over ranks. These are the interval features of the model (prefixed im_).
"""
import datetime
import glob
import json
import os
import re
import time

import numpy as np

from .intervals import EMPTY, clip, events_overlap, measure, merge, overlap, union
from .layers import LayerMap
from .trace import read_shard

LAYERS = ("F", "ITEM", "RD", "RP", "CK")


def _stats_windows(stats_path, tz=None):
    """Epoch windows from DLIO's <rank>_per_epoch_stats.json, in microseconds since the Unix epoch.

    DLIO writes local wall-clock times without a zone; `tz` names the zone of the machine that ran
    the job (for example "America/Chicago"). None uses the zone of this machine.
    """
    zone = None
    if tz:
        from zoneinfo import ZoneInfo

        zone = ZoneInfo(tz)
    d = json.load(open(stats_path))

    def us(s):
        dt = datetime.datetime.fromisoformat(s)
        dt = dt.replace(tzinfo=zone) if zone else dt.astimezone()
        return dt.timestamp() * 1e6

    out = []
    for k in sorted((k for k in d if k.isdigit()), key=int):
        v = d[k]
        end = v.get("end") or (v.get("block1") or {}).get("end")
        if v.get("start") and end:
            out.append((us(v["start"]), us(end)))
    return out


def analyze_shard(path, workers, stats_path=None, batch_size=None, layer_map=None, stats_tz=None, threads=1,
                  index_dir=None):
    """Per-epoch metrics of one rank. Returns a dict with an `epochs` list of metric dicts.

    Epoch windows come from explicit epoch events if the trace has them, else from DLIO's
    per-epoch stats file, else from the extent of each epoch's compute events.
    """
    t0 = time.time()
    rows, compute_by_tid = read_shard(path, layer_map, threads, index_dir)
    main = max(compute_by_tid, key=compute_by_tid.get) if compute_by_tid else None
    by_layer = {}
    for tid, k, ts, du, ep in rows:
        by_layer.setdefault(k, []).append((ts, du, tid, ep))
    events = {}
    for k, v in by_layer.items():
        a = np.array([(x[0], x[1]) for x in v], dtype=np.float64)
        events[k] = (a[:, 0], a[:, 0] + a[:, 1], np.array([x[2] == main for x in v]), np.array([x[3] for x in v]))

    def get(k, workers_only=False):
        if k not in events:
            return EMPTY
        s, e, on_main, _ = events[k]
        if workers_only:
            return s[~on_main], e[~on_main]
        return s, e

    wk = workers > 0  # with no workers the loader runs on the main thread
    raw = dict(C=get("C"), F=get("F"), ITEM=get("ITEM"), RD=get("RD", wk), RP=get("RP", wk), CK=get("CK"))
    U = {k: union(*v) for k, v in raw.items()}

    window_source = None
    ep_s, ep_e = get("EP")
    if len(ep_s):
        o = np.argsort(ep_s)
        wins = list(zip(ep_s[o], ep_e[o]))
        window_source = "explicit_epoch_event"
    else:
        wins = []
        if stats_path and os.path.exists(stats_path):
            try:
                cand = _stats_windows(stats_path, stats_tz)
                cs, _ = raw["C"]
                if cand and len(cs):
                    # use the stats only if they line up with the trace: most compute events inside
                    inside = sum(((cs >= a) & (cs < b)).sum() for a, b in cand)
                    if inside >= 0.9 * len(cs):
                        wins = cand
                        window_source = "dlio_per_epoch_stats"
            except Exception:
                wins = []
        if not wins and "C" in events:
            s, e, _, eps = events["C"]
            if (eps >= 0).any():
                for ep in sorted(set(eps[eps >= 0].tolist())):
                    m = eps == ep
                    wins.append((s[m].min(), e[m].max()))
                window_source = "compute_extent_by_epoch"

    out = []
    cs_raw, ce_raw = raw["C"]
    for i, (ws, we) in enumerate(wins):
        T = we - ws
        if T <= 0:
            continue
        c = clip(U["C"], ws, we)
        r = dict(epoch=i + 1, T_us=T, compute_cov=measure(c) / T, stall=1 - measure(c) / T)
        for k in LAYERS:
            u = clip(U[k], ws, we)
            a = measure(u)
            r["act_" + k] = a / T
            r["un_" + k] = (a - overlap(u, c)) / T
            s, e = raw[k]
            if len(s):
                m = (s >= ws) & (s < we)
                ee = np.minimum(e[m], we)
                r["sum_" + k] = float((ee - s[m]).sum()) / T
                r["usum_" + k] = r["sum_" + k] - events_overlap(s[m], ee, c) / T
                r["n_" + k] = int(m.sum())
            else:
                r["sum_" + k] = 0.0
                r["usum_" + k] = 0.0
                r["n_" + k] = 0
        nested = [clip(U["RP"], ws, we)]
        nested.append(merge(nested[-1], clip(U["RD"], ws, we)))
        nested.append(merge(nested[-1], clip(U["ITEM"], ws, we)))
        nested.append(merge(nested[-1], clip(U["CK"], ws, we)))
        cum = [measure(x) - overlap(x, c) for x in nested]
        r["s_posix"] = cum[0] / T
        r["s_reader"] = (cum[1] - cum[0]) / T
        r["s_loader"] = (cum[2] - cum[1]) / T
        r["s_ckpt"] = (cum[3] - cum[2]) / T
        r["s_idle"] = r["stall"] - cum[3] / T
        r["workers"] = workers
        for k in ("ITEM", "RD", "RP"):
            r["busy_" + k.lower()] = r["sum_" + k] / max(workers, 1)
        if len(cs_raw):
            m = (cs_raw >= ws) & (cs_raw < we)
            r["n_steps"] = int(m.sum())
            r["comp_dur_sum_us"] = float((ce_raw[m] - cs_raw[m]).sum())
        else:
            r["n_steps"] = 0
            r["comp_dur_sum_us"] = 0.0
        out.append(r)
    return dict(shard=os.path.basename(path), main_tid=main, n_events=len(rows), seconds=time.time() - t0,
                workers=workers, batch_size=batch_size, window_source=window_source, epochs=out)


def find_shards(trace_dir):
    """(shard path, DLIO per-epoch stats path) for every trace-<i>-of-<n>.pfw[.gz] in trace_dir."""
    paths = sorted(glob.glob(os.path.join(trace_dir, "trace-*-of-*.pfw"))
                   + glob.glob(os.path.join(trace_dir, "trace-*-of-*.pfw.gz")))
    out = []
    for p in paths:
        i = int(re.search(r"trace-(\d+)-of-(\d+)\.pfw", os.path.basename(p)).group(1))
        out.append((p, os.path.join(trace_dir, f"{i}_per_epoch_stats.json")))
    return out


def _analyze_job(job):
    path, workers, stats_path, batch_size, layer_map_path, stats_tz, threads, index_dir = job
    lm = LayerMap(layer_map_path) if layer_map_path else None
    try:
        return analyze_shard(path, workers, stats_path, batch_size, lm, stats_tz, threads, index_dir)
    except Exception as e:
        # native reader errors cannot be pickled back to the parent: pass the message instead
        raise RuntimeError(f"{path}: {type(e).__name__}: {e}") from None


def analyze_run(trace_dir, workers, batch_size=None, processes=1, layer_map_path=None, stats_tz=None, threads=1,
                index_dir=None):
    """analyze_shard for every shard of a run, `processes` shards at a time."""
    jobs = [(p, workers, sp, batch_size, layer_map_path, stats_tz, threads, index_dir)
            for p, sp in find_shards(trace_dir)]
    if not jobs:
        return []
    if processes <= 1:
        return [_analyze_job(j) for j in jobs]
    from multiprocessing import Pool

    with Pool(min(processes, len(jobs))) as pool:
        return pool.map(_analyze_job, jobs, chunksize=1)


def epochs_frame(shards):
    import pandas as pd

    return pd.DataFrame([dict(rank=sh["shard"], batch_size=sh.get("batch_size"), **e)
                         for sh in shards for e in sh["epochs"]])


def run_row(shards, batch_size=None):
    """One row of interval features for a run: steady epochs, mean per rank, median and max over ranks."""
    import pandas as pd

    df = epochs_frame(shards)
    nan = float("nan")
    if df.empty:
        return dict(status="NO_EPOCHS")
    steady_source = "steady_epochs_ge2"
    sub = df[df.epoch >= 2]
    if sub.empty:
        sub = df
        steady_source = "all_epochs_fallback(no epoch>=2)"
    item_traced = int(df["n_ITEM"].sum() > 0)
    reader_traced = int(df["n_RD"].sum() > 0)
    d = pd.DataFrame(dict(
        rank=sub["rank"], epoch=sub.epoch,
        E=sub.stall, E_posix=sub.s_posix, E_ckpt=sub.s_ckpt,
        E_decode=sub.s_reader if reader_traced else nan,
        E_loader=sub.s_loader if item_traced else nan,
        E_idle=sub.s_idle if item_traced else nan,
        S=sub.busy_item if item_traced else nan,
        B_posix=sub.busy_rp,
    ))
    d["E_other"] = d.E - d.E_posix - d.E_ckpt
    d["S_cpu"] = (sub.busy_item - sub.busy_rp).clip(lower=0) if item_traced else nan
    # rate-normalised: exposed time per step against compute per step, read time per sample
    T = sub["T_us"]
    steps = sub["n_steps"].replace(0, np.nan)
    exp_per_step = sub.stall * T / steps
    comp_per_step = sub["comp_dur_sum_us"] / steps
    if item_traced:
        samples = sub["n_ITEM"].replace(0, np.nan)
        samp_src = "ITEM_events"
    elif batch_size and not np.isnan(batch_size):
        samples = steps * float(batch_size)
        samp_src = "steps_x_batch_size"
    else:
        samples = pd.Series(np.nan, index=sub.index)
        samp_src = "unavailable"
    read_us = sub["sum_RP"] * T
    d["exposure_per_step_s"] = exp_per_step / 1e6
    d["compute_per_step_s"] = comp_per_step / 1e6
    d["read_time_per_sample_s"] = read_us / samples / 1e6
    d["exposure_ratio"] = exp_per_step / comp_per_step
    d["read_ratio"] = (read_us / samples) / comp_per_step
    d["T_s"] = T / 1e6
    d["n_steps"] = sub["n_steps"]
    cols = [c for c in d.columns if c not in ("rank", "epoch")]
    rk = d.groupby("rank")[cols].mean()
    row = dict(status="OK")
    for c in cols:
        row[c + "_med"] = rk[c].median()
        if c not in ("T_s", "n_steps"):
            row[c + "_max"] = rk[c].max()
    em = rk["E"].median()
    row["spread"] = rk["E"].max() / em if em and em > 0 else nan
    ws = sorted({s["window_source"] for s in shards if s["window_source"]})
    row.update(window_source="+".join(ws), loader_events_traced=item_traced, reader_events_traced=reader_traced,
               sample_source=samp_src, steady_source=steady_source, n_ranks=int(rk.shape[0]),
               n_epochs_total=int(df.epoch.max()), n_epochs_steady=int(sub.epoch.nunique()),
               steady_single_epoch=float(steady_source.startswith("all_epochs_fallback")),
               workers=shards[0]["workers"] if shards else nan)
    return row
