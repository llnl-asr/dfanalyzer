import abc
import colorsys
import dataclasses as dc
import json
import math
import structlog
from dftracer.utils import DataFrame, Series
from pathlib import Path
from rich.console import Console
from rich.table import Table
from typing import Dict, List, Optional

logger = structlog.get_logger()

from .analysis_utils import is_missing, nan_as_null
from .checkpoint_table import write_table
from .config import OutputConfig
from .constants import COL_PROC_NAME, HUMANIZED_LAYERS, GiB, Layer, MiB
from .types import (
    AnalysisResult,
    RawStats,
    ViewKey,
    humanized_view_name,
    view_name,
)


def _numbers(flat_view: DataFrame, name: str, default: float, rows: int | None = None) -> Series:
    """Column `name` of `flat_view` with NaN as missing and integers kept exact.

    A missing column gives `default` on `rows` rows, one row when `rows` is None (the pandas `get` fallback).
    """
    if name not in flat_view.columns:
        return Series(
            [default] * (1 if rows is None else rows), dtype="int64" if isinstance(default, int) else "float64"
        )
    return nan_as_null(flat_view[name])


def _finite(values: Series) -> Series:
    """The finite values of a numeric Series, missing, NaN and infinite values left out."""
    values = values.astype("float64")
    return values.filter(values.is_finite().fillna(False))


def _any_nonzero(values: Series) -> bool:
    return bool((values != 0).fillna(False).any())


@dc.dataclass
class OutputLayerMetrics:
    time: float
    count: int
    size: float
    ops: float
    bandwidth: float
    num_files: int
    num_processes: int
    u_time: Optional[float]
    u_count: Optional[int]
    u_size: Optional[float]
    data_count: Optional[int] = None


@dc.dataclass
class OutputSummary:
    job_time: float
    layer_metrics: Dict[Layer, OutputLayerMetrics]
    layers: List[Layer]
    time_granularity: float
    time_resolution: float
    trace_event_count: int
    profile_event_count: int
    total_event_count: int
    unique_file_count: int
    unique_host_count: int
    unique_process_count: int


class Output(abc.ABC):
    def __init__(
        self,
        compact: bool = False,
        name: str = "",
        root_only: bool = False,
        view_names: List[str] = [],
    ):
        self.compact = compact
        self.name = name
        self.root_only = root_only
        self.view_names = view_names

    def handle_result(self, result: AnalysisResult):
        raise NotImplementedError

    def _compute_raw_stats(self, result: AnalysisResult) -> RawStats:
        raw_stats = result.raw_stats
        if isinstance(raw_stats, dict):
            raw_stats = RawStats(**raw_stats)
        return raw_stats

    def _create_summary(self, result: AnalysisResult, view_key: ViewKey, raw_stats: Optional[RawStats] = None) -> OutputSummary:
        flat_view = result.flat_views[view_key]
        if raw_stats is None:
            raw_stats = self._compute_raw_stats(result)
        summary = OutputSummary(
            job_time=float(raw_stats.job_time),
            layer_metrics={},
            layers=result.layers,
            time_granularity=float(raw_stats.time_granularity),
            time_resolution=float(raw_stats.time_resolution),
            trace_event_count=int(raw_stats.trace_event_count),
            profile_event_count=int(raw_stats.profile_event_count),
            total_event_count=int(raw_stats.total_event_count),
            unique_file_count=int(raw_stats.unique_file_count),
            unique_host_count=int(raw_stats.unique_host_count),
            unique_process_count=int(raw_stats.unique_process_count),
        )
        is_process_based = view_key[-1] == COL_PROC_NAME
        time_metric = 'time_sum' if is_process_based else 'time_proc_max'
        for layer in result.layers:
            times = _numbers(flat_view, f"{layer}_{time_metric}", 0.0)
            time = times.max() if is_process_based else times.sum()
            count = _numbers(flat_view, f"{layer}_count_sum", 0).sum()
            data_count = None
            if f"{layer}_data_count_sum" in flat_view.columns:
                data_counts = nan_as_null(flat_view[f"{layer}_data_count_sum"])
                if data_counts.null_count < len(data_counts):
                    data_count = data_counts.sum()
            size = None
            if 'posix' in layer:
                size = _numbers(flat_view, f"{layer}_size_sum", 0.0).sum()
            num_files = _numbers(flat_view, f"{layer}_file_name_nunique", 0.0).max()
            num_processes = _numbers(flat_view, f"{layer}_proc_name_nunique", 0.0).max()
            u_time_col = f"u_{layer}_{time_metric}"
            u_time = None
            u_count = None
            u_size = None
            if u_time_col in flat_view.columns:
                rows = flat_view.num_rows
                u_time_mask = (_numbers(flat_view, u_time_col, 0.0) > 0).fillna(False)
                u_times = _numbers(flat_view, u_time_col, 0.0).filter(u_time_mask)
                u_time = 0.0
                if _any_nonzero(u_times):
                    u_time = u_times.max() if is_process_based else u_times.sum()
                u_counts = _numbers(flat_view, f"{layer}_count_sum", 0, rows).filter(u_time_mask)
                u_count = u_counts.sum() if _any_nonzero(u_counts) else 0
                if 'posix' in layer:
                    u_sizes = _numbers(flat_view, f"{layer}_size_sum", 0.0, rows).filter(u_time_mask)
                    u_size = u_sizes.sum() if _any_nonzero(u_sizes) else 0.0
            summary.layer_metrics[layer] = OutputLayerMetrics(
                time=float('nan') if is_missing(time) else float(time),
                count=int(count),
                size=float('nan') if is_missing(size) else float(size),
                ops=float('nan') if is_missing(time) or time == 0 else float(count / time),
                bandwidth=float('nan') if is_missing(time) or is_missing(size) or time == 0 else float(size / time),
                num_files=0 if is_missing(num_files) else int(num_files),
                num_processes=0 if is_missing(num_processes) else int(num_processes),
                u_time=None if is_missing(u_time) else float(u_time),
                u_count=None if is_missing(u_count) else int(u_count),
                u_size=None if is_missing(u_size) else float(u_size),
                data_count=None if is_missing(data_count) else int(data_count),
            )
        return summary

    def _humanized_layer_name(self, name: str) -> str:
        return HUMANIZED_LAYERS.get(name, name)

    @staticmethod
    def _additional_metric_scale_and_unit(metric: str):
        metric_lower = metric.lower()
        if metric_lower.endswith('_gbps'):
            return GiB, 'GB/s'
        if metric_lower.endswith('_mbps'):
            return MiB, 'MB/s'
        if metric_lower.endswith('_gb'):
            return GiB, 'GB'
        if metric_lower.endswith('_mb'):
            return MiB, 'MB'
        return 1.0, '-'


class ConsoleOutput(Output):
    def __init__(
        self,
        compact: bool = False,
        name: str = "",
        root_only: bool = False,
        show_debug: bool = False,
        show_header: bool = True,
        view_names: List[str] = [],
    ):
        super().__init__(compact, name, root_only, view_names)
        self.show_debug = show_debug
        self.show_header = show_header

    def handle_result(self, result: AnalysisResult):
        raw_stats = self._compute_raw_stats(result)
        print_objects = []
        for view_key in result.flat_views:
            if view_key[-1] not in result.view_types:
                continue
            summary = self._create_summary(result=result, view_key=view_key, raw_stats=raw_stats)
            summary_table = self._create_summary_table(summary=summary, view_key=view_key)
            layer_breakdown_table = self._create_layer_breakdown_table(summary=summary, view_key=view_key)
            print_objects.append(summary_table)
            additional_metrics_table = self._create_additional_metrics_table(result=result, view_key=view_key)
            if additional_metrics_table is not None:
                print_objects.append(additional_metrics_table)
            print_objects.append(layer_breakdown_table)
        facts_table = self._create_facts_table(result)
        if facts_table is not None:
            print_objects.append(facts_table)
        console = Console(record=True)
        console.print(*print_objects)

    def _create_facts_table(self, result: AnalysisResult):
        """Summarize analysis facts (when facts.enabled) so they're visible on the
        console -- grouped by (fact_type, view) with count, peak severity, and tags.
        Returns None when no facts were produced."""
        facts = [f for fl in (result.analysis_facts or {}).values() for f in fl]
        if not facts:
            return None
        from collections import defaultdict
        agg = defaultdict(lambda: {"count": 0, "sev": 0.0, "label": "", "tags": set()})
        for f in facts:
            a = agg[(f.fact_type, getattr(f.window, "view_type", None) or "-")]
            a["count"] += 1
            sev = f.severity.score if f.severity else 0.0
            if sev >= a["sev"]:
                a["sev"] = sev
                a["label"] = f.severity.label if f.severity else ""
            a["tags"].update(f.opportunity_tags or [])
        table = Table(title=f"Analysis Facts ({len(facts)} total)")
        table.add_column("Fact Type")
        table.add_column("View")
        table.add_column("Count", justify="right")
        table.add_column("Peak Severity")
        table.add_column("Opportunity Tags")
        for (ft, vt), a in sorted(agg.items()):
            table.add_row(ft, vt, str(a["count"]),
                          f"{a['label']} ({a['sev']:.2f})" if a["label"] else f"{a['sev']:.2f}",
                          ", ".join(sorted(a["tags"])))
        return table

    def _create_layer_breakdown_table(self, summary: OutputSummary, view_key: ViewKey) -> Table:
        show_overlap = any(
            summary.layer_metrics[layer].count > 0 and summary.layer_metrics[layer].u_time is not None
            for layer in summary.layers
        )
        breakdown_table = Table(title="Layer Breakdown", title_style="bold cyan", expand=True)
        breakdown_table.add_column("Layer", style="bold")
        breakdown_table.add_column("Time (s)", justify="right")
        breakdown_table.add_column("Ops", justify="right")
        breakdown_table.add_column("Ops/sec", justify="right")
        breakdown_table.add_column("Size (MB)", justify="right")
        breakdown_table.add_column("Bandwidth (MB/s)", justify="right")
        if show_overlap:
            breakdown_table.add_column("Est. compute overlap", justify="right")
            breakdown_table.caption = (
                "Estimated compute overlap compares grouped durations, not exact event intersections."
            )
        for layer in summary.layers:
            layer_metrics = summary.layer_metrics[layer]
            if layer_metrics.count == 0:
                continue
            time_str = self._format_val(layer_metrics.time)
            count_str = self._format_val(layer_metrics.count, fmt_int=True)
            size_str = '-'
            if not is_missing(layer_metrics.size):
                size_value = layer_metrics.size / MiB
                size_str = self._format_val(size_value)
            ops_str = f"{layer_metrics.ops:.3f}"
            bandwidth_str = '-'
            if not is_missing(layer_metrics.bandwidth):
                bandwidth_str = f"{layer_metrics.bandwidth / MiB:.3f}"
            row = [
                self._humanized_layer_name(layer),
                time_str,
                count_str,
                ops_str,
                size_str,
                bandwidth_str,
            ]
            if show_overlap:
                row.append(self._format_overlap_pct(layer_metrics.time, layer_metrics.u_time))
            breakdown_table.add_row(*row)
        return breakdown_table

    def _create_summary_table(self, summary: OutputSummary, view_key: ViewKey) -> Table:
        view_name = humanized_view_name(view_key, ' ')

        summary_table = Table(title=f"{view_name} Summary", title_style='bold green', expand=True)
        summary_table.add_column(header='Metric', style='bold')
        summary_table.add_column(header='Unit', style='italic')
        summary_table.add_column(header='Value', justify='right')

        summary_table.add_row('Job Time', 'seconds', f"{summary.job_time:.3f}")
        summary_table.add_row('Trace Count', 'count', f"{summary.trace_event_count:,}")
        summary_table.add_row('Profile Count', 'count', f"{summary.profile_event_count:,}")
        summary_table.add_row('Total Count', 'count', f"{summary.total_event_count:,}")
        summary_table.add_row('Total Files', 'count', f"{summary.unique_file_count:,}")
        summary_table.add_row('Total Nodes', 'count', f"{summary.unique_host_count:,}")
        summary_table.add_row('Total Processes', 'count', f"{summary.unique_process_count:,}")

        for layer in summary.layers:
            layer_name = self._humanized_layer_name(layer)
            layer_metrics = summary.layer_metrics[layer]
            if layer_metrics.count == 0:
                continue
            summary_table.add_row(f"{layer_name} Count", 'count', f"{layer_metrics.count:,}")
            if layer_metrics.size > 0:
                avg_xfer_size = (
                    f"{layer_metrics.size / layer_metrics.data_count / MiB:.3f}"
                    if layer_metrics.data_count is not None and layer_metrics.data_count > 0
                    else 'N/A'
                )
                summary_table.add_row(f"{layer_name} Size", 'MB', f"{layer_metrics.size / MiB:.3f}")
                summary_table.add_row(f"{layer_name} Bandwidth", 'MB/s', f"{layer_metrics.bandwidth / MiB:.3f}")
                summary_table.add_row(f"{layer_name} Avg Transfer Size", 'MB', avg_xfer_size)

        return summary_table

    def _create_additional_metrics_table(self, result: AnalysisResult, view_key: ViewKey) -> Optional[Table]:
        if not result.additional_metrics:
            return None

        flat_view = result.flat_views[view_key]
        view_type = view_key[-1]
        view_additional_metrics = result.additional_metrics.get(view_type, [])
        if not view_additional_metrics:
            return None
        view_name = humanized_view_name(view_key, ' ')
        additional_table = Table(title=f"{view_name} Additional Metrics", title_style='bold magenta', expand=True)
        additional_table.add_column(header='Metric', style='bold')
        additional_table.add_column(header='Unit', style='italic')
        additional_table.add_column(header='Non-null', justify='right')
        additional_table.add_column(header='Min', justify='right')
        additional_table.add_column(header='Mean', justify='right')
        additional_table.add_column(header='Max', justify='right')

        found_metric = False
        for metric in view_additional_metrics:
            if metric not in flat_view.columns:
                continue
            scale, unit = self._additional_metric_scale_and_unit(metric)
            metric_series = _finite(flat_view[metric]) / scale
            non_null = len(metric_series)
            if non_null == 0:
                additional_table.add_row(metric, unit, "0", "-", "-", "-")
                found_metric = True
                continue
            additional_table.add_row(
                metric,
                unit,
                f"{non_null:,}",
                f"{float(metric_series.min()):.3f}",
                f"{float(metric_series.mean()):.3f}",
                f"{float(metric_series.max()):.3f}",
            )
            found_metric = True

        if not found_metric:
            return None
        return additional_table

    def _format_val(self, value: float, fmt_int=False) -> str:
        if value is None or value == 0:
            return '-'
        if fmt_int:
            return f"{int(value):,}"
        return f"{value:.3f}"

    def _format_overlap_pct(self, time: float, u_time: Optional[float]) -> str:
        if u_time is None or not math.isfinite(time) or time <= 0 or not math.isfinite(u_time):
            return 'N/A'
        ovlp_pct = max(0.0, min(1.0, 1.0 - u_time / time))
        color = self._percentage_color(ovlp_pct)
        return f"[{color}]{ovlp_pct:.0%}[/{color}]"

    def _percentage_color(self, percentage: float) -> str:
        """
        Convert overlap percentage (0.0-1.0) to color name in hex (for rich).
        0% = red, 100% = green
        """
        percentage = max(0.0, min(1.0, percentage))  # Clamp to [0, 1]
        # HSV: Hue 0.0 (red) to 0.33 (green)
        h = percentage * 0.33  # red to green
        r, g, b = colorsys.hsv_to_rgb(h, 1.0, 1.0)
        return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


class JSONOutput(Output):
    def __init__(
        self,
        compact: bool = False,
        file_path: str = "",
        name: str = "",
        root_only: bool = False,
        view_names: List[str] = [],
    ):
        super().__init__(compact, name, root_only, view_names)
        self.file_path = file_path

    def handle_result(self, result: AnalysisResult):
        raw_stats = self._compute_raw_stats(result)
        output = {
            "schema_version": "1",
            "raw_stats": self._create_raw_stats(raw_stats=raw_stats),
            "views": {},
        }
        for view_key in result.flat_views:
            if view_key[-1] not in result.view_types:
                continue
            summary = self._create_summary(result=result, view_key=view_key, raw_stats=raw_stats)
            output["views"][view_name(view_key, separator="/")] = {
                "summary": self._create_summary_payload(summary=summary),
                "additional_metrics": self._create_additional_metrics_payload(result=result, view_key=view_key),
            }

        output_path = self._resolve_output_path()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, allow_nan=False)
            f.write("\n")

    def _resolve_output_path(self) -> Path:
        return Path(self.file_path or "dfanalyzer_output.json")

    @staticmethod
    def _to_int_or_none(value):
        if is_missing(value):
            return None
        return int(value)

    @staticmethod
    def _to_float_or_none(value):
        """`value` as a float, or None when it is missing or not finite, so `allow_nan=False` never fails."""
        if value is None or not math.isfinite(value):
            return None
        return float(value)

    def _create_raw_stats(self, raw_stats: RawStats):
        return {
            "job_time_s": self._to_float_or_none(raw_stats.job_time),
            "time_granularity_s": self._to_float_or_none(raw_stats.time_granularity),
            "time_resolution_ns": self._to_int_or_none(raw_stats.time_resolution),
            "total_event_count": self._to_int_or_none(raw_stats.total_event_count),
            "unique_file_count": self._to_int_or_none(raw_stats.unique_file_count),
            "unique_host_count": self._to_int_or_none(raw_stats.unique_host_count),
            "unique_process_count": self._to_int_or_none(raw_stats.unique_process_count),
        }

    def _create_summary_payload(self, summary: OutputSummary):
        summary_payload = {
            "job_time_s": self._to_float_or_none(summary.job_time),
            "total_event_count": self._to_int_or_none(summary.total_event_count),
            "unique_file_count": self._to_int_or_none(summary.unique_file_count),
            "unique_host_count": self._to_int_or_none(summary.unique_host_count),
            "unique_process_count": self._to_int_or_none(summary.unique_process_count),
            "time_granularity_s": self._to_float_or_none(summary.time_granularity),
            "time_resolution_ns": self._to_int_or_none(summary.time_resolution),
            "layers": {},
        }
        for layer in summary.layers:
            metrics = summary.layer_metrics[layer]
            summary_payload["layers"][layer] = {
                "time_s": self._to_float_or_none(metrics.time),
                "count": self._to_int_or_none(metrics.count),
                "size_bytes": self._to_float_or_none(metrics.size),
                "ops_per_s": self._to_float_or_none(metrics.ops),
                "bandwidth_bps": self._to_float_or_none(metrics.bandwidth),
                "num_files": self._to_int_or_none(metrics.num_files),
                "num_processes": self._to_int_or_none(metrics.num_processes),
                "u_time_s": self._to_float_or_none(metrics.u_time),
                "u_count": self._to_int_or_none(metrics.u_count),
                "u_size_bytes": self._to_float_or_none(metrics.u_size),
            }
        return summary_payload

    def _create_additional_metrics_payload(self, result: AnalysisResult, view_key: ViewKey):
        payload = {}
        flat_view = result.flat_views[view_key]
        view_type = view_key[-1]
        view_additional_metrics = result.additional_metrics.get(view_type, [])
        for metric in view_additional_metrics:
            if metric not in flat_view.columns:
                continue
            scale, unit = self._additional_metric_scale_and_unit(metric)
            metric_series = _finite(flat_view[metric]) / scale
            non_null = len(metric_series)
            metric_payload = {
                "unit": unit,
                "non_null": non_null,
                "min": None,
                "mean": None,
                "max": None,
            }
            if non_null > 0:
                metric_payload.update(
                    {
                        "min": self._to_float_or_none(metric_series.min()),
                        "mean": self._to_float_or_none(metric_series.mean()),
                        "max": self._to_float_or_none(metric_series.max()),
                    }
                )
            payload[metric] = metric_payload
        return payload


class CSVOutput(Output):
    def handle_result(self, result: AnalysisResult):
        raise NotImplementedError("CSVOutput is not implemented yet.")


class SQLiteOutput(Output):
    def __init__(
        self,
        compact: bool = False,
        group_behavior: bool = False,
        name: str = "",
        root_only: bool = False,
        run_db_path: str = "",
        view_names: List[str] = [],
    ):
        super().__init__(compact, name, root_only, view_names)
        self.run_db_path = run_db_path

    def handle_result(self, result: AnalysisResult):
        raise NotImplementedError("SQLiteOutput is not implemented yet.")


class FileOutput(Output):
    """output=file: write the offline deliverable bundle to ``path``.

    Writes facts.jsonl (analysis facts, one envelope per call -> per window in
    streaming), detail_view_*.pfw.gz (the per-entity views as dftracer-utils tables,
    read back with `checkpoint_table.read_table`), and raw_stats.json. The table writer can
    also leave its index in a hidden .dftindex folder.
    Consumed by ``dfdiagnoser input=file``. Distinct from the checkpoint, which
    only caches hlm/main_view/raw_stats for recompute.
    """

    def __init__(self, path: str = "", compact: bool = False, name: str = "",
                 root_only: bool = False, view_names: List[str] = []):
        super().__init__(compact, name, root_only, view_names)
        self.path = path
        self._facts_started = False

    def _resolve_dir(self) -> Path:
        return Path(self.path or ".")

    def handle_result(self, result: AnalysisResult):
        out_dir = self._resolve_dir()
        out_dir.mkdir(parents=True, exist_ok=True)

        # facts.jsonl — one fact envelope per call (per window in streaming);
        # truncate on the first write of this run, append thereafter.
        if result.analysis_facts:
            facts_path = out_dir / "facts.jsonl"
            with facts_path.open("w" if not self._facts_started else "a", encoding="utf-8") as fh:
                fh.write(result.to_fact_envelope().to_json())
                fh.write("\n")
            self._facts_started = True
            logger.info("file_output.facts", path=str(facts_path))

        for view_key, flat_view in result.flat_views.items():
            name = f"detail_view_{'_'.join(view_key)}"
            write_table(flat_view, str(out_dir / f"{name}.pfw.gz"), name)

        # raw_stats.json — run context
        try:
            raw_stats = self._compute_raw_stats(result)
            stats_dict = dc.asdict(raw_stats) if dc.is_dataclass(raw_stats) else dict(raw_stats)
            with (out_dir / "raw_stats.json").open("w", encoding="utf-8") as fh:
                json.dump(stats_dict, fh, indent=2, default=str)
        except Exception:
            logger.warning("file_output.raw_stats_failed", exc_info=True)


def build_output(config: OutputConfig, run_dir: str) -> Output:
    """The output `config` describes. Files that are given no path go to `run_dir`."""
    kwargs = config.model_dump(exclude={"kind", "path"})
    if config.kind == "json":
        return JSONOutput(file_path=config.path or f"{run_dir}/dfanalyzer_output.json", **kwargs)
    if config.kind == "file":
        return FileOutput(path=config.path or run_dir, **kwargs)
    if config.kind == "sqlite":
        return SQLiteOutput(run_db_path=config.path or "", **kwargs)
    if config.kind == "csv":
        return CSVOutput(**kwargs)
    return ConsoleOutput(**kwargs)
