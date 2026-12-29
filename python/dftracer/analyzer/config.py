import copy
import dataclasses as dc
import logging
import os
import socket
import time
import warnings
from pydantic import ConfigDict, NonNegativeInt, PositiveFloat, PositiveInt
from pydantic.dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Literal, Optional

from .constants import COL_TIME_RANGE
from .overrides import ConfigError, apply_overrides
from .types import ViewMetricBoundaries
from .utils.env_utils import get_bool_env_var, get_int_env_var


CHECKPOINT_VIEWS = get_bool_env_var("DFANALYZER_CHECKPOINT_VIEWS", False)
CLUSTER_RESTART_TIMEOUT_SECONDS = get_int_env_var("DFANALYZER_CLUSTER_RESTART_TIMEOUT_SECONDS", 120)
DERIVED_POSIX_METRICS = {
    'data': 'io_cat == 1 or io_cat == 2',
    'read': 'io_cat == 1',
    'write': 'io_cat == 2',
    'metadata': 'io_cat == 3',
    'close': 'io_cat == 3 and func_name.str.contains("close") and ~func_name.str.contains("dir")',
    'open': 'io_cat == 3 and func_name.str.contains("open") and ~func_name.str.contains("dir")',
    'seek': 'io_cat == 3 and func_name.str.contains("seek")',
    'stat': 'io_cat == 3 and func_name.str.contains("stat")',
    'other': 'io_cat == 6',
    'sync': 'io_cat == 7',
}
DERIVED_POSIX_SIZE_METRICS = ('data', 'read', 'write')


# Values are checked when a config is made and when a field is set, and unknown fields are refused.
_CHECKED = ConfigDict(extra="forbid", validate_assignment=True, defer_build=True)


@dataclass(config=_CHECKED)
class AnalyzerPresetConfig:
    additional_metrics: Optional[Dict[str, Dict[str, str]]] = dc.field(default_factory=dict)
    async_layers: Optional[List[str]] = dc.field(default_factory=list)
    # Discover distinct `cat` values at runtime and build one layer per category.
    auto_layers_by_category: Optional[bool] = False
    derived_metrics: Optional[Dict[str, Dict[str, str]]] = dc.field(default_factory=dict)
    layer_defs: Dict[str, Optional[str]] = dc.field(default_factory=dict)
    layer_deps: Optional[Dict[str, Optional[str]]] = dc.field(default_factory=dict)
    logical_views: Optional[Dict[str, Dict[str, Optional[str]]]] = dc.field(default_factory=dict)
    name: str = ""
    size_derived_metrics: Optional[Dict[str, List[str]]] = dc.field(default_factory=dict)
    size_layers: Optional[List[str]] = dc.field(default_factory=list)
    unscored_metrics: Optional[List[str]] = dc.field(default_factory=list)


@dataclass(config=_CHECKED)
class AnalyzerPresetConfigPOSIX(AnalyzerPresetConfig):
    derived_metrics: Optional[Dict[str, Dict[str, str]]] = dc.field(
        default_factory=lambda: {
            'posix': dict(DERIVED_POSIX_METRICS),
        }
    )
    layer_defs: Dict[str, Optional[str]] = dc.field(
        default_factory=lambda: {
            'posix': 'cat.str.contains("posix|stdio")',
        }
    )
    logical_views: Optional[Dict[str, Dict[str, Optional[str]]]] = dc.field(
        default_factory=lambda: {
            'file_name': {
                'file_dir': None,
                'file_pattern': None,
            },
            'proc_name': {
                'host_name': 'proc_name.str.split("#").str[1]',
                'proc_id': 'proc_name.str.split("#").str[2]',
                'thread_id': 'proc_name.str.split("#").str[3]',
            },
        }
    )
    name: str = "posix"
    size_derived_metrics: Optional[Dict[str, List[str]]] = dc.field(
        default_factory=lambda: {
            'posix': list(DERIVED_POSIX_SIZE_METRICS),
        }
    )
    size_layers: Optional[List[str]] = dc.field(default_factory=lambda: ['posix'])


@dataclass(config=_CHECKED)
class AnalyzerPresetConfigAuto(AnalyzerPresetConfig):
    """Catch-all preset: an ``app`` boundary layer plus one auto-discovered
    layer per distinct ``cat`` in the trace. Scored on operations/second."""

    auto_layers_by_category: Optional[bool] = True
    derived_metrics: Optional[Dict[str, Dict[str, str]]] = dc.field(
        default_factory=lambda: {'app': {}}
    )
    # None => match every event (fallback when no categories are found).
    layer_defs: Dict[str, Optional[str]] = dc.field(
        default_factory=lambda: {'app': None}
    )
    layer_deps: Optional[Dict[str, Optional[str]]] = dc.field(
        default_factory=lambda: {'app': None}
    )
    logical_views: Optional[Dict[str, Dict[str, Optional[str]]]] = dc.field(
        default_factory=lambda: {
            'proc_name': {
                'host_name': 'proc_name.str.split("#").str[1]',
                'proc_id': 'proc_name.str.split("#").str[2]',
                'thread_id': 'proc_name.str.split("#").str[3]',
            },
        }
    )
    name: str = "auto"


@dataclass(config=_CHECKED)
class AnalyzerPresetConfigDLIO(AnalyzerPresetConfig):
    async_layers: Optional[List[str]] = dc.field(
        default_factory=lambda: [
            'data_loader',
            'data_loader_fork',
            'reader',
            'reader_posix',
            'posix',
            # 'reader_posix_lustre',
            # 'reader_posix_ssd',
            # 'checkpoint_posix_lustre',
            # 'checkpoint_posix_ssd',
        ]
    )
    derived_metrics: Optional[Dict[str, Dict[str, str]]] = dc.field(
        default_factory=lambda: {
            'app': {},
            'training': {},
            'epoch': {},
            'compute': {},
            'fetch_data': {},
            'checkpoint': {},
            'data_loader': {
                'init': 'func_name.str.contains("init")',
                'item': 'func_name.str.contains("item")',
            },
            'data_loader_fork': {},
            'reader': {
                'close': 'func_name.str.contains(".close")',
                'open': 'func_name.str.contains(".open")',  # e.g. NPZReader.open
                'preprocess': 'func_name.str.contains(".preprocess")',
                'sample': 'func_name.str.contains(".get_sample")',
            },
            'posix': dict(DERIVED_POSIX_METRICS),
            'reader_posix': dict(DERIVED_POSIX_METRICS),
            # 'reader_posix_lustre': DERIVED_POSIX_METRICS,
            # 'reader_posix_ssd': DERIVED_POSIX_METRICS,
            'checkpoint_posix': dict(DERIVED_POSIX_METRICS),
            # 'checkpoint_posix_lustre': DERIVED_POSIX_METRICS,
            # 'checkpoint_posix_ssd': DERIVED_POSIX_METRICS,
            'other_posix': dict(DERIVED_POSIX_METRICS),
            # 'other_posix_lustre': DERIVED_POSIX_METRICS,
            # 'other_posix_ssd': DERIVED_POSIX_METRICS,
        }
    )
    layer_defs: Dict[str, Optional[str]] = dc.field(
        default_factory=lambda: {
            'app': 'func_name.isin(["DLIOBenchmark.initialize", "DLIOBenchmark.run"])',
            'training': 'func_name == "DLIOBenchmark.run"',
            'epoch': 'func_name == "DLIOBenchmark._train"',
            'compute': 'cat == "ai_framework"',
            'fetch_data': 'func_name.isin(["<module>.iter", "fetch-data.iter", "loop.iter"])',
            'checkpoint': 'cat == "checkpoint"',
            'data_loader': 'cat == "data_loader" & ~func_name.isin(["loop.iter", "loop.yield"])',
            'data_loader_fork': 'cat == "posix" & func_name == "fork"',
            'reader': 'cat == "reader"',
            'posix': 'cat.str.contains("posix|stdio")',
            'reader_posix': 'cat.str.contains("posix|stdio") & cat.str.contains("_reader")',
            # 'reader_posix_lustre': 'cat.str.contains("posix|stdio") & cat.str.contains("_reader_lustre")',
            # 'reader_posix_ssd': 'cat.str.contains("posix|stdio") & cat.str.contains("_reader_ssd")',
            'checkpoint_posix': 'cat.str.contains("posix|stdio") & cat.str.contains("_checkpoint")',
            # 'checkpoint_posix_lustre': 'cat.str.contains("posix|stdio") & cat.str.contains("_checkpoint_lustre")',
            # 'checkpoint_posix_ssd': 'cat.str.contains("posix|stdio") & cat.str.contains("_checkpoint_ssd")',
            # 'other_posix': 'cat.isin(["posix", "stdio"]) & func_name != "fork"',
            # 'other_posix_lustre': 'cat.isin(["posix_lustre", "stdio_lustre"])',
            # 'other_posix_ssd': 'cat.isin(["posix_ssd", "stdio_ssd"])',
        }
    )
    layer_deps: Optional[Dict[str, Optional[str]]] = dc.field(
        default_factory=lambda: {
            'app': None,
            'training': 'app',
            'epoch': 'training',
            'compute': 'epoch',
            'fetch_data': 'epoch',
            'checkpoint': 'epoch',
            'data_loader': 'fetch_data',
            'data_loader_fork': 'fetch_data',
            'reader': 'data_loader',
            'posix': None,
            'reader_posix': 'reader',
            # 'reader_posix_lustre': 'reader',
            # 'reader_posix_ssd': 'reader',
            'checkpoint_posix': 'checkpoint',
            # 'checkpoint_posix_lustre': 'checkpoint',
            # 'checkpoint_posix_ssd': 'checkpoint',
            # 'other_posix': None,
            # 'other_posix_lustre': 'other_posix',
            # 'other_posix_ssd': 'other_posix',
        }
    )
    logical_views: Optional[Dict[str, Dict[str, Optional[str]]]] = dc.field(
        default_factory=lambda: {
            'file_name': {
                'file_dir': None,
                'file_pattern': None,
            },
            'proc_name': {
                'host_name': 'proc_name.str.split("#").str[1]',
                'proc_id': 'proc_name.str.split("#").str[2]',
                'thread_id': 'proc_name.str.split("#").str[3]',
            },
        }
    )
    name: str = "dlio"
    size_derived_metrics: Optional[Dict[str, List[str]]] = dc.field(
        default_factory=lambda: {
            'posix': list(DERIVED_POSIX_SIZE_METRICS),
            'reader_posix': list(DERIVED_POSIX_SIZE_METRICS),
            'checkpoint_posix': list(DERIVED_POSIX_SIZE_METRICS),
        }
    )
    size_layers: Optional[List[str]] = dc.field(
        default_factory=lambda: [
            'posix',
            'reader_posix',
            'checkpoint_posix',
        ]
    )
    unscored_metrics: Optional[List[str]] = dc.field(default_factory=list)


@dataclass(config=_CHECKED)
class AnalyzerPresetConfigAI(AnalyzerPresetConfigDLIO):
    derived_metrics: Optional[Dict[str, Dict[str, str]]] = dc.field(
        default_factory=lambda: {
            'app': {},
            'training': {},
            'epoch': {},
            'compute': {},
            'fetch_data': {},
            'checkpoint': {},
            'comm': {},
            'device': {},
            'data_loader': {
                'init': 'func_name.str.contains("init")',
                'item': 'func_name.str.contains("item")',
            },
            'data_loader_fork': {},
            'reader': {
                'close': 'func_name.str.contains(".close")',
                'open': 'func_name.str.contains(".open")',
                'preprocess': 'func_name.str.contains(".preprocess")',
                'sample': 'func_name.str.contains(".get_sample")',
            },
            'posix': dict(DERIVED_POSIX_METRICS),
            'reader_posix': dict(DERIVED_POSIX_METRICS),
            'checkpoint_posix': dict(DERIVED_POSIX_METRICS),
            'other_posix': dict(DERIVED_POSIX_METRICS),
        }
    )
    layer_defs: Dict[str, Optional[str]] = dc.field(
        default_factory=lambda: {
            'app': 'func_name == "ai_root"',
            'training': 'cat == "pipeline" & func_name == "train"',
            'epoch': 'cat == "pipeline" & func_name.str.startswith("epoch")',
            'compute': 'cat == "compute"',
            'fetch_data': 'func_name == "fetch.iter"',
            'checkpoint': 'cat == "checkpoint"',
            'comm': 'cat == "comm"',
            'device': 'cat == "device"',
            'data_loader': 'cat.isin(["data", "data_loader", "dataloader"])',
            'data_loader_fork': 'cat == "posix" & func_name == "fork"',
            'reader': 'cat == "reader" or func_name == "preprocess"',
            'posix': 'cat.str.contains("posix|stdio")',
            'reader_posix': 'cat.str.contains("posix|stdio") & cat.str.contains("_reader")',
            # 'reader_posix_lustre': 'cat.str.contains("posix|stdio") & cat.str.contains("_reader_lustre")',
            # 'reader_posix_ssd': 'cat.str.contains("posix|stdio") & cat.str.contains("_reader_ssd")',
            'checkpoint_posix': 'cat.str.contains("posix|stdio") & cat.str.contains("_checkpoint")',
            # 'checkpoint_posix_lustre': 'cat.str.contains("posix|stdio") & cat.str.contains("_checkpoint_lustre")',
            # 'checkpoint_posix_ssd': 'cat.str.contains("posix|stdio") & cat.str.contains("_checkpoint_ssd")',
            # 'other_posix': 'cat.isin(["posix", "stdio"]) & func_name != "fork"',
            # 'other_posix_lustre': 'cat.isin(["posix_lustre", "stdio_lustre"])',
            # 'other_posix_ssd': 'cat.isin(["posix_ssd", "stdio_ssd"])',
        }
    )
    layer_deps: Optional[Dict[str, Optional[str]]] = dc.field(
        default_factory=lambda: {
            'app': None,
            'training': 'app',
            'epoch': 'training',
            'compute': 'epoch',
            'fetch_data': 'epoch',
            'checkpoint': 'epoch',
            'comm': 'epoch',
            'device': 'epoch',
            'data_loader': 'fetch_data',
            'data_loader_fork': 'fetch_data',
            'reader': 'data_loader',
            'posix': None,
            'reader_posix': 'reader',
            'checkpoint_posix': 'checkpoint',
        }
    )
    name: str = "ai"


@dataclass(config=_CHECKED)
class AnalyzerConfig:
    checkpoint: Optional[bool] = True
    checkpoint_dir: Optional[str] = None  # None => "<run_dir>/checkpoints"
    profile_distribution: Literal["uniform", "weighted"] = "uniform"
    profile_time_granularity: Optional[PositiveFloat] = 5.0
    preset: Optional[AnalyzerPresetConfig] = None  # None => detected from the trace
    quantile_stats: Optional[bool] = False
    time_approximate: Optional[bool] = True
    time_granularity: PositiveFloat = 1.0
    time_resolution: PositiveFloat = 1e6
    time_sliced: Optional[bool] = False
    # Compute a layer's views in this process when its main view is provably smaller
    # than this. The per-view Dask machinery costs seconds regardless of size,
    # and these frames are routinely a few hundred rows. 0 keeps everything on
    # Dask, which is also how to exercise that path in tests.
    view_materialize_max_bytes: NonNegativeInt = 256 * 1024**2


@dataclass(config=_CHECKED)
class DFTracerAnalyzerConfig(AnalyzerConfig):
    assign_epochs: Optional[bool] = False
    # When trace_path points at a dftracer_organize output dir (has manifest.json),
    # restrict loading to these groups. None or empty means "read everything".
    trace_groups: Optional[List[str]] = None


def _default_local_directory() -> str:
    root = os.environ.get("DFTRACER_DASK_LOCAL_DIR", os.environ.get("TMPDIR", "/tmp"))
    return f"{root}/dftracer-{os.environ.get('USER', 'anon')}/0"


@dataclass(config=_CHECKED)
class ClusterConfig:
    # Dask worker scratch dir, overridable via DFTRACER_DASK_LOCAL_DIR (then
    # TMPDIR, then /tmp), under a per-user subpath.
    local_directory: Optional[str] = dc.field(default_factory=_default_local_directory)


@dataclass(config=_CHECKED)
class ExternalClusterConfig(ClusterConfig):
    restart_on_connect: Optional[bool] = False
    scheduler_address: Optional[str] = None  # required


@dataclass(config=_CHECKED)
class AutoClusterConfig(ClusterConfig):
    """Start in this process, and fall back to a local cluster if the trace is big.

    The scan runs here first, one file group at a time, accumulating the
    aggregated frames. If they outgrow `max_bytes` the partial scan is
    dropped, a `LocalCluster` is started, and the read is redone across its
    workers. Small traces therefore never pay for a cluster, and large ones are
    not asked to fit in one process.

    Gating on the aggregated size rather than the trace's size on disk is
    deliberate: the C++ indexer aggregates before Python sees anything, and how
    much it collapses depends on time buckets x processes x categories, not on
    bytes. Across the bundled fixtures the ratio of aggregated size to on-disk
    size varies about twentyfold, so no threshold on file size predicts this.
    """

    # Aggregated frame bytes, not trace bytes on disk. Generous next to what the
    # fixtures produce (under a megabyte), while staying well inside the memory
    # a single process can hold as frames.
    max_bytes: NonNegativeInt = 256 * 1024 * 1024
    # Used only if the budget is exceeded and a cluster has to be started.
    host: Optional[str] = None
    memory_limit: Optional[int] = None
    n_workers: Optional[PositiveInt] = None
    processes: Optional[bool] = True
    silence_logs: Optional[int] = logging.CRITICAL


@dataclass(config=_CHECKED)
class InProcessClusterConfig(ClusterConfig):
    """Run the analysis in this process, with no scheduler and no workers.

    Everything the analyzer would send to a cluster is executed inline by
    `NullClient`. Worth choosing when the cluster costs more than it buys:
    startup and teardown are ~1.8s of an 11.9s run on the `dftracer-ai`
    fixture, and the workers reserve memory that a hosted deployment may not
    have. Views are already computed in this process whenever they are small enough
    (see `view_materialize_max_bytes`), so for small traces the cluster is
    largely orchestration overhead.

    Not a good choice for traces too large to aggregate in one process: the
    whole trace is read here rather than staying spread across workers.
    """

    local_directory: Optional[str] = None


@dataclass(config=_CHECKED)
class JobQueueClusterSchedulerConfig:
    dashboard_address: Optional[str] = None
    host: Optional[str] = dc.field(default_factory=socket.gethostname)


@dataclass(config=_CHECKED)
class JobQueueClusterConfig(ClusterConfig):
    cores: PositiveInt = 16  # ncores
    death_timeout: Optional[int] = 60
    # Further arguments of the cluster class, set with `+cluster.<name>=<value>`.
    extra: Dict[str, Any] = dc.field(default_factory=dict)
    job_directives_skip: Optional[List[str]] = dc.field(default_factory=list)
    job_extra_directives: Optional[List[str]] = dc.field(default_factory=list)
    log_directory: Optional[str] = ""
    memory: Optional[str] = None
    processes: Optional[PositiveInt] = 1  # nnodes
    scheduler_options: Optional[JobQueueClusterSchedulerConfig] = dc.field(
        default_factory=JobQueueClusterSchedulerConfig
    )


@dataclass(config=_CHECKED)
class LocalClusterConfig(ClusterConfig):
    # Further arguments of `LocalCluster`, set with `+cluster.<name>=<value>`.
    extra: Dict[str, Any] = dc.field(default_factory=dict)
    host: Optional[str] = None
    memory_limit: Optional[int] = None
    n_workers: Optional[PositiveInt] = None
    processes: Optional[bool] = True
    silence_logs: Optional[int] = logging.CRITICAL


@dataclass(config=_CHECKED)
class LSFClusterConfig(JobQueueClusterConfig):
    use_stdin: Optional[bool] = True


@dataclass(config=_CHECKED)
class PBSClusterConfig(JobQueueClusterConfig):
    pass


@dataclass(config=_CHECKED)
class SLURMClusterConfig(JobQueueClusterConfig):
    pass


@dataclass(config=_CHECKED)
class OutputConfig:
    compact: Optional[bool] = False
    name: Optional[str] = ""
    root_only: Optional[bool] = True
    view_names: Optional[List[str]] = dc.field(default_factory=list)


@dataclass(config=_CHECKED)
class ConsoleOutputConfig(OutputConfig):
    show_debug: Optional[bool] = False
    show_header: Optional[bool] = True


@dataclass(config=_CHECKED)
class JSONOutputConfig(OutputConfig):
    file_path: Optional[str] = ""


@dataclass(config=_CHECKED)
class CSVOutputConfig(OutputConfig):
    pass


@dataclass(config=_CHECKED)
class SQLiteOutputConfig(OutputConfig):
    run_db_path: Optional[str] = ""


@dataclass(config=_CHECKED)
class FileOutputConfig(OutputConfig):
    path: str = ""


@dataclass(config=_CHECKED)
class FactsConfig:
    enabled: bool = False
    eval_mode: Literal["rule", "metric"] = "rule"  # how facts are built: 'rule' (YAML conditions) | 'metric' (metric-score driven)
    eval_rule_file: str = ""  # consulted when eval_mode == 'rule'
    emit_flat_views: bool = True
    emit_mode: Literal["aggregate", "detail"] = "aggregate"  # fact granularity: 'aggregate' (per-view rollup) | 'detail' (per-entity)
    strict_time_semantics: bool = True
    allow_mixed_time_aggregates: bool = False


def _default_run_dir() -> str:
    return time.strftime("outputs/%Y-%m-%d/%H-%M-%S")


@dataclass(config=_CHECKED)
class Config:
    analyzer: AnalyzerConfig = dc.field(default_factory=DFTracerAnalyzerConfig)
    cluster: ClusterConfig = dc.field(default_factory=AutoClusterConfig)
    debug: Optional[bool] = False
    facts: FactsConfig = dc.field(default_factory=FactsConfig)
    exclude_characteristics: Optional[List[str]] = dc.field(default_factory=list)
    logical_view_types: Optional[bool] = False
    # Level of the dftracer-utils logger on stderr; debug=true overrides it with "debug".
    # dfanalyzer's own log always goes to the log file in the run directory.
    log_level: Literal["trace", "debug", "info", "warn", "warning", "error", "off", "none"] = "warn"
    metric_boundaries: Optional[ViewMetricBoundaries] = dc.field(default_factory=dict)
    output: OutputConfig = dc.field(default_factory=ConsoleOutputConfig)
    # Holds the log file, and the checkpoints and output files that are given no path.
    run_dir: str = dc.field(default_factory=_default_run_dir)
    trace_path: Optional[str] = None
    verbose: Optional[bool] = False
    view_types: Optional[List[str]] = dc.field(default_factory=lambda: [COL_TIME_RANGE])
    unoverlapped_posix_only: Optional[bool] = False


@dataclass(config=_CHECKED)
class ClusterAppConfig:
    """The config of `dfanalyzer-cluster`."""

    cluster: ClusterConfig = dc.field(default_factory=LocalClusterConfig)
    debug: Optional[bool] = False
    verbose: Optional[bool] = False


PRESET_CONFIGS = {
    "posix": AnalyzerPresetConfigPOSIX,
    "auto": AnalyzerPresetConfigAuto,
    "dlio": AnalyzerPresetConfigDLIO,
    "ai": AnalyzerPresetConfigAI,
}

# Clusters that `dfanalyzer-cluster` can start.
CLUSTER_APP_GROUPS = {
    "cluster": {
        "local": LocalClusterConfig,
        "lsf": LSFClusterConfig,
        "pbs": PBSClusterConfig,
        "slurm": SLURMClusterConfig,
    },
}

CONFIG_GROUPS = {
    "analyzer": {"dftracer": DFTracerAnalyzerConfig},
    "analyzer/preset": PRESET_CONFIGS,
    "cluster": {
        "auto": AutoClusterConfig,
        "external": ExternalClusterConfig,
        "none": InProcessClusterConfig,
        **CLUSTER_APP_GROUPS["cluster"],
    },
    "output": {
        "console": ConsoleOutputConfig,
        "json": JSONOutputConfig,
        "csv": CSVOutputConfig,
        "sqlite": SQLiteOutputConfig,
        "file": FileOutputConfig,
    },
}

_HYDRA_RUN_DIR_KEYS = ("hydra.run.dir", "hydra.runtime.output_dir")


def _translate_hydra_overrides(overrides: Iterable[str]) -> List[str]:
    """Turn the Hydra keys for the run directory into `run_dir`, and refuse the other ones."""
    translated = []
    run_dirs = set()
    for override in overrides:
        key, _, value = override.lstrip("+~").partition("=")
        if key in _HYDRA_RUN_DIR_KEYS:
            run_dirs.add(value)
            override = f"run_dir={value}"
        elif key.startswith(("hydra.", "hydra/")):
            raise ConfigError(f"{override!r}: dfanalyzer no longer uses Hydra; the run directory is set with run_dir=")
        translated.append(override)
    if len(run_dirs) > 1:
        raise ConfigError(f"{' and '.join(_HYDRA_RUN_DIR_KEYS)} differ; set one directory with run_dir=")
    if run_dirs:
        warnings.warn(f"{', '.join(_HYDRA_RUN_DIR_KEYS)} are deprecated, use run_dir=", FutureWarning, stacklevel=3)
    return translated


def load_config(overrides: Iterable[str] = ()) -> Config:
    """The default config with `overrides` applied; see `overrides.py` for their syntax."""
    return apply_overrides(Config(), _translate_hydra_overrides(overrides), CONFIG_GROUPS)


def resolve_config(config: Config) -> Config:
    """A copy of `config` with the paths that default to the run directory filled in."""
    config = copy.deepcopy(config)
    if config.analyzer.checkpoint_dir is None:
        config.analyzer.checkpoint_dir = f"{config.run_dir}/checkpoints"
    if isinstance(config.output, JSONOutputConfig) and not config.output.file_path:
        config.output.file_path = f"{config.run_dir}/dfanalyzer_output.json"
    if isinstance(config.output, FileOutputConfig) and not config.output.path:
        config.output.path = config.run_dir
    if isinstance(config.cluster, ExternalClusterConfig) and not config.cluster.scheduler_address:
        raise ConfigError("cluster=external needs cluster.scheduler_address=<address>")
    return config
