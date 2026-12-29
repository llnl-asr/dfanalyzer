"""The config of dfanalyzer, as pydantic models. See `overrides.py` for how one is built."""

import copy
import logging
import re
import time
import warnings
from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt
from typing import Annotated, Any, Dict, Iterable, List, Literal, Mapping, Optional, Tuple, Union

from .constants import COL_TIME_RANGE
from .overrides import ConfigError, ConfigModel, Document, Untyped, parse_setting, set_value, validate
from .presets import DETECT, Preset
from .utils.env_utils import get_bool_env_var, get_int_env_var


CHECKPOINT_VIEWS = get_bool_env_var("DFANALYZER_CHECKPOINT_VIEWS", False)
CLUSTER_RESTART_TIMEOUT_SECONDS = get_int_env_var("DFANALYZER_CLUSTER_RESTART_TIMEOUT_SECONDS", 120)


class AnalyzerConfig(ConfigModel):
    kind: Literal["dftracer"] = "dftracer"
    assign_epochs: bool = False
    checkpoint: bool = True
    checkpoint_dir: Optional[str] = None  # None => "<run_dir>/checkpoints"
    profile_distribution: Literal["uniform", "weighted"] = "uniform"
    profile_time_granularity: Optional[PositiveFloat] = 5.0
    quantile_stats: bool = False
    time_approximate: bool = True
    time_granularity: PositiveFloat = 1.0
    time_resolution: PositiveFloat = 1e6
    time_sliced: bool = False
    # When trace_path points at a dftracer_organize output dir (has manifest.json),
    # restrict loading to these groups. None or empty means "read everything".
    trace_groups: Optional[List[str]] = None
    # Compute a layer's views in this process when its main view is provably smaller
    # than this. The per-view Dask machinery costs seconds regardless of size,
    # and these frames are routinely a few hundred rows. 0 keeps everything on
    # Dask, which is also how to exercise that path in tests.
    view_materialize_max_bytes: NonNegativeInt = 256 * 1024**2


class AutoClusterConfig(ConfigModel):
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

    kind: Literal["auto"] = "auto"
    # Aggregated frame bytes, not trace bytes on disk. Generous next to what the
    # fixtures produce (under a megabyte), while staying well inside the memory
    # a single process can hold as frames.
    max_bytes: NonNegativeInt = 256 * 1024 * 1024
    # Used only if the budget is exceeded and a cluster has to be started.
    host: Optional[str] = None
    local_directory: Optional[str] = None  # None => see `default_local_directory`
    memory_limit: Optional[int] = None
    n_workers: Optional[PositiveInt] = None
    processes: Optional[bool] = True
    silence_logs: Optional[int] = logging.CRITICAL


class InProcessClusterConfig(ConfigModel):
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

    kind: Literal["none"] = "none"
    local_directory: Optional[str] = None


class ExternalClusterConfig(ConfigModel):
    """Connect to a cluster that is already running, such as one from `dfanalyzer-cluster`."""

    kind: Literal["external"] = "external"
    scheduler_address: str
    local_directory: Optional[str] = None
    restart_on_connect: bool = False


class LocalClusterConfig(ConfigModel):
    kind: Literal["local"] = "local"
    # Further arguments of `LocalCluster`.
    extra: Dict[str, Untyped] = {}
    host: Optional[str] = None
    local_directory: Optional[str] = None  # None => see `default_local_directory`
    memory_limit: Optional[int] = None
    n_workers: Optional[PositiveInt] = None
    processes: Optional[bool] = True
    silence_logs: Optional[int] = logging.CRITICAL


class JobQueueSchedulerConfig(ConfigModel):
    dashboard_address: Optional[str] = None
    host: Optional[str] = None  # None => the name of this host


class JobQueueClusterConfig(ConfigModel):
    cores: PositiveInt = 16  # ncores
    death_timeout: Optional[int] = 60
    # Further arguments of the cluster class.
    extra: Dict[str, Untyped] = {}
    job_directives_skip: List[str] = []
    job_extra_directives: List[str] = []
    local_directory: Optional[str] = None  # None => see `default_local_directory`
    log_directory: Optional[str] = ""
    memory: Optional[str] = None
    processes: Optional[PositiveInt] = 1  # nnodes
    scheduler_options: JobQueueSchedulerConfig = Field(default_factory=JobQueueSchedulerConfig)


class LSFClusterConfig(JobQueueClusterConfig):
    kind: Literal["lsf"] = "lsf"
    use_stdin: Optional[bool] = True


class PBSClusterConfig(JobQueueClusterConfig):
    kind: Literal["pbs"] = "pbs"


class SLURMClusterConfig(JobQueueClusterConfig):
    kind: Literal["slurm"] = "slurm"


ClusterConfig = Annotated[
    Union[
        AutoClusterConfig,
        ExternalClusterConfig,
        InProcessClusterConfig,
        LocalClusterConfig,
        LSFClusterConfig,
        PBSClusterConfig,
        SLURMClusterConfig,
    ],
    Field(discriminator="kind"),
]


class BaseOutputConfig(ConfigModel):
    compact: bool = False
    name: str = ""
    root_only: bool = True
    view_names: List[str] = []


class ConsoleOutputConfig(BaseOutputConfig):
    kind: Literal["console"] = "console"
    show_debug: bool = False
    show_header: bool = True


class JSONOutputConfig(BaseOutputConfig):
    kind: Literal["json"] = "json"
    path: Optional[str] = None  # None => "<run_dir>/dfanalyzer_output.json"


class CSVOutputConfig(BaseOutputConfig):
    kind: Literal["csv"] = "csv"


class SQLiteOutputConfig(BaseOutputConfig):
    kind: Literal["sqlite"] = "sqlite"
    path: Optional[str] = None


class FileOutputConfig(BaseOutputConfig):
    kind: Literal["file"] = "file"
    path: Optional[str] = None  # None => "<run_dir>"


OutputConfig = Annotated[
    Union[ConsoleOutputConfig, JSONOutputConfig, CSVOutputConfig, SQLiteOutputConfig, FileOutputConfig],
    Field(discriminator="kind"),
]


class FactsConfig(ConfigModel):
    enabled: bool = False
    # How facts are built: from the conditions of a YAML rule file, or from metric scores.
    eval_mode: Literal["rule", "metric"] = "rule"
    eval_rule_file: str = ""  # used when eval_mode == "rule"
    emit_flat_views: bool = True
    # One fact per view, or one per entity.
    emit_mode: Literal["aggregate", "detail"] = "aggregate"
    strict_time_semantics: bool = True
    allow_mixed_time_aggregates: bool = False


def _default_run_dir() -> str:
    return time.strftime("outputs/%Y-%m-%d/%H-%M-%S")


class Config(ConfigModel):
    trace_path: Optional[str] = None
    # Holds the log file, and the checkpoints and output files that are given no path.
    run_dir: str = Field(default_factory=_default_run_dir)
    preset: Preset = Field(default_factory=lambda: Preset(extends=DETECT))
    analyzer: AnalyzerConfig = Field(default_factory=AnalyzerConfig)
    cluster: ClusterConfig = Field(default_factory=AutoClusterConfig)
    output: OutputConfig = Field(default_factory=ConsoleOutputConfig)
    facts: FactsConfig = Field(default_factory=FactsConfig)
    view_types: List[str] = [COL_TIME_RANGE]
    logical_view_types: bool = False
    exclude_characteristics: List[str] = []
    metric_boundaries: Dict[str, Dict[str, Untyped]] = {}
    unoverlapped_posix_only: bool = False
    # Level of the dftracer-utils logger on stderr; debug=true overrides it with "debug".
    # dfanalyzer's own log always goes to the log file in the run directory.
    log_level: Literal["trace", "debug", "info", "warn", "warning", "error", "off", "none"] = "warn"
    debug: bool = False
    verbose: bool = False


# Sections that can be given as one word, and the field that the word is for.
_SHORTHANDS = {"analyzer": "kind", "cluster": "kind", "output": "kind", "preset": "extends"}

Setting = Union[str, Tuple[str, Any]]


def _section(key: str, value: Any) -> Any:
    return {_SHORTHANDS[key]: value} if key in _SHORTHANDS and isinstance(value, str) else value


def load_config(
    settings: Iterable[Setting] = (),
    document: Optional[Mapping[str, Any]] = None,
    default_cluster: str = "auto",
) -> Config:
    """The config of `document`, such as a YAML file has, with `settings` on top.

    A setting is `"key=value"`, or a key with a parsed value. The ones that choose a preset, a
    cluster or an output come first whatever the order, and drop what was set for another choice.
    """
    config: Document = {
        "preset": {"extends": DETECT},
        "cluster": {"kind": default_cluster},
        "output": {"kind": "console"},
    }
    for key, value in copy.deepcopy(dict(document or {})).items():
        value = _section(key, value)
        same_kind = isinstance(value, dict) and value.get("kind", config.get(key, {}).get("kind")) == config.get(
            key, {}
        ).get("kind")
        if key in ("cluster", "output") and same_kind:
            config[key].update(value)
        else:
            config[key] = value

    settings = list(settings)
    pairs = [translate_old_setting(s) if isinstance(s, str) else s for s in settings]
    _warn_about_hydra(settings)
    for key, value in sorted(pairs, key=lambda pair: pair[0] not in _SHORTHANDS):
        value = _section(key, value)
        if key in _SHORTHANDS and isinstance(value, dict):
            field, current = _SHORTHANDS[key], config.get(key)
            if isinstance(current, dict) and len(value) == 1 and current.get(field) == value.get(field):
                continue
        set_value(config, key, value)
    return validate(Config, config)


# Keys of the versions that used Hydra.
_HYDRA_RUN_DIR_KEYS = ("hydra.run.dir", "hydra.runtime.output_dir")
_RENAMED = {
    **dict.fromkeys(_HYDRA_RUN_DIR_KEYS, "run_dir"),
    "analyzer/preset": "preset",
    "output.file_path": "output.path",
    "output.run_db_path": "output.path",
}
_OLD_PRESET_KEYS = {
    "async_layers": "preset.layers.<layer>.is_async",
    "auto_layers_by_category": "preset.discover_layers",
    "derived_metrics": "preset.layers.<layer>.metrics",
    "layer_defs": "preset.layers.<layer>.where",
    "layer_deps": "preset.layers.<layer>.parent",
    "size_derived_metrics": "preset.layers.<layer>.size_metrics",
    "size_layers": "preset.layers.<layer>.sizes",
}


def translate_old_setting(text: str) -> Tuple[str, Any]:
    """Parse a setting, also one in the form that Hydra took: `+key=value`, `~key` or an old key."""
    body = text.lstrip("+~")
    key, _, value = body.partition("=")
    if text.startswith("~"):
        body, value = f"{key}=null", "null"
    if key in _RENAMED:
        body = f"{_RENAMED[key]}={value}"
    elif key.startswith(("hydra.", "hydra/")):
        raise ConfigError(f"{text!r}: dfanalyzer no longer uses Hydra; the run directory is set with run_dir=")
    elif key.startswith("analyzer.preset."):
        field = key.split(".")[2]
        if field in _OLD_PRESET_KEYS:
            raise ConfigError(f"{text!r}: presets are now defined per layer; use {_OLD_PRESET_KEYS[field]}")
        body = body[len("analyzer.") :]
    elif text.startswith("+") and re.fullmatch(r"cluster\.\w+", key) and not _is_cluster_field(key[len("cluster.") :]):
        body = f"cluster.extra.{body[len('cluster.') :]}"
    return parse_setting(body)


def _is_cluster_field(name: str) -> bool:
    return any(name in model.model_fields for model in (AutoClusterConfig, ExternalClusterConfig, LSFClusterConfig))


def _warn_about_hydra(settings: Iterable[Setting]) -> None:
    given = {s.lstrip("+").partition("=")[::2] for s in settings if isinstance(s, str)}
    run_dirs = {value for key, value in given if key in _HYDRA_RUN_DIR_KEYS}
    if len(run_dirs) > 1:
        raise ConfigError(f"{' and '.join(_HYDRA_RUN_DIR_KEYS)} differ; set one directory with run_dir=")
    if run_dirs:
        warnings.warn(f"{', '.join(_HYDRA_RUN_DIR_KEYS)} are deprecated, use run_dir=", FutureWarning, stacklevel=3)


def config_document(config: Config) -> Document:
    """What to save of `config` so that `load_config` gives it again, for a run of its own."""
    document = config.model_dump(exclude={"run_dir"})
    document["preset"] = config.preset.model_dump(exclude_unset=True)
    return document
