# Cladia

Cladia learns when and how to fix deep learning I/O stalls from cross-layer traces. From one
traced run of a training job, it recommends a fix, a ranked list of fixes or no change, and
reports the measured quantities that drove the choice.

This folder holds the code that accompanies the paper *Cladia: Learning When and How to Fix Deep
Learning I/O Stalls from Cross-Layer Traces*. It uses the DFAnalyzer of this repository (two
levels up) for its layer summaries, through `Analyzer.analyze_events`.

## Layout

| Path | Contents |
|---|---|
| `src/` | the Python package `cladia`: trace reading, interval metrics, features, model, decisions |
| `configs/` | which trace events form each layer (`layers.yaml`), storage tiers (`storage_tiers.yaml`) |
| `tests/` | unit tests on synthetic traces |
| `outputs/` | where runs write their results (not tracked) |

## Install

Cladia is used from a checkout of this repository. With [uv](https://docs.astral.sh/uv/):

```bash
cd papers/cladia
uv sync --extra dev        # installs Cladia, this repository's DFAnalyzer and dftracer-utils
uv run pytest
```

## A run

Cladia reads one run directory: the DFTracer trace files (`trace-<i>-of-<n>.pfw[.gz]`) and a
`run.json` that describes the run. For a DLIO run, `run.json` can point to DLIO's resolved config,
and Cladia reads the dataset, loader, batch and checkpoint settings from it:

```json
{"preset": "dlio", "dlio_config": ".hydra/config.yaml", "checkpoint": {"tier": "shared"}}
```

For other workloads, `run.json` gives the same settings directly; `src/runconfig.py` lists every
field. Nodes and ranks are counted from the trace. The storage tier is `shared` (a parallel or
network file system) or `local`; when `run.json` does not give it, Cladia derives it from the
checkpoint location with the rules in `configs/storage_tiers.yaml`.

```python
from cladia.features import feature_row
row = feature_row("path/to/run", processes=8)   # config_*, im_*, ls_* and ds_demand_over_supply
```

## Status

| Step | State |
|---|---|
| Interval metrics from DFTracer traces | done |
| Layer summaries through DFAnalyzer | done |
| Feature table | done |
| Model, decisions and explanations | to do |
| Trace collection and examples | to do |
| Walkthrough | to do |
