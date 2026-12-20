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
| `configs/` | which trace events form each layer (`layers.yaml`) |
| `tests/` | unit tests on synthetic traces |
| `outputs/` | where runs write their results (not tracked) |

## Install

Cladia is used from a checkout of this repository. With [uv](https://docs.astral.sh/uv/):

```bash
cd papers/cladia
uv sync --extra dev        # installs Cladia, this repository's DFAnalyzer and dftracer-utils
uv run pytest
```

## Status

| Step | State |
|---|---|
| Interval metrics from DFTracer traces | done |
| Layer summaries through DFAnalyzer | done |
| Feature table | to do |
| Model, decisions and explanations | to do |
| Trace collection and examples | to do |
| Walkthrough | to do |
