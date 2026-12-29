import copy
import dataclasses as dc
import structlog
import warnings
from contextlib import AbstractContextManager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Callable, Dict, Iterable, List, Optional, Union, cast

from .analyzer import Analyzer
from .cluster import ClientType, ClusterType, ExternalCluster, build_cluster, connect_cluster
from .config import AnalyzerConfig, Config, DFTracerAnalyzerConfig, load_config, resolve_config
from .dftracer import DFTracerAnalyzer
from .output import Output, build_output
from .overrides import ConfigError
from .types import ViewType
from .utils.log_utils import configure_library_logging, configure_logging, log_block
from .utils.preset_utils import choose_preset
from .utils.warning_utils import filter_warnings


try:
    __version__ = version("dftracer-analyzer")
except PackageNotFoundError:
    # package is not installed
    pass

filter_warnings()

LOG_FILE_NAME = "dftracer.analyzer.log"


@dataclass
class DFAnalyzerInstance:
    analyzer: Analyzer
    client: ClientType
    cluster: ClusterType
    config: Config
    output: Output

    @property
    def hydra_config(self) -> Config:
        """The old name of `config`."""
        warnings.warn("hydra_config is deprecated, use config", FutureWarning, stacklevel=2)
        return self.config

    def analyze_trace(
        self,
        view_types: Optional[List[ViewType]] = None,
        extra_columns: Optional[Dict[str, str]] = None,
        extra_columns_fn: Optional[Callable[[dict], dict]] = None,
    ):
        """Analyze the trace using the configured analyzer."""
        if self.config.trace_path is None:
            raise ConfigError("trace_path is not set")
        return self.analyzer.analyze_trace(
            exclude_characteristics=self.config.exclude_characteristics or [],
            extra_columns=extra_columns,
            extra_columns_fn=extra_columns_fn,
            logical_view_types=bool(self.config.logical_view_types),
            metric_boundaries=copy.deepcopy(self.config.metric_boundaries or {}),
            trace_path=self.config.trace_path,
            unoverlapped_posix_only=self.config.unoverlapped_posix_only,
            view_types=view_types or cast(List[ViewType], self.config.view_types or []),
        )

    def shutdown(self):
        """Shutdown the Dask client and cluster."""
        self.client.close()
        if not isinstance(self.cluster, ExternalCluster):
            self.cluster.close()


def build_analyzer(config: AnalyzerConfig, **kwargs) -> Analyzer:
    """The analyzer `config` describes. `kwargs` are the arguments that are not part of it."""
    if not isinstance(config, DFTracerAnalyzerConfig):
        raise ConfigError(f"no analyzer for {type(config).__name__}")
    fields = {f.name: copy.deepcopy(getattr(config, f.name)) for f in dc.fields(config)}
    return DFTracerAnalyzer(**fields, **kwargs)


def init_analyzer(
    config: Union[Config, Iterable[str]] = (),
    block: Callable[[str], AbstractContextManager] = log_block,
) -> DFAnalyzerInstance:
    """Set up logging, the cluster, the analyzer and the output.

    `config` is a `Config`, or the overrides the command line takes, such as
    `["analyzer/preset=ai", "trace_path=/path/to/traces"]`. `block` reports the setup steps.
    """
    if isinstance(config, str):
        raise TypeError("config must be a Config or a list of overrides, not one string")
    config = resolve_config(config if isinstance(config, Config) else load_config(config))

    log_file = f"{config.run_dir}/{LOG_FILE_NAME}"
    log_level = "debug" if config.debug else "info"
    configure_logging(log_file=log_file, level=log_level)
    library_log_level = "debug" if config.debug else config.log_level
    configure_library_logging(library_log_level)
    structlog.get_logger().info("Starting dfanalyzer")

    with block("Cluster setup"):
        cluster = build_cluster(config.cluster)
        client = connect_cluster(cluster)

    with log_block("Configuring logging on all Dask workers"):
        client.run(configure_logging, log_file=log_file, level=log_level)
        client.run(configure_library_logging, library_log_level)

    with block("Analyzer setup"):
        with log_block("detect_preset"):
            config.analyzer.preset = choose_preset(config)
        analyzer = build_analyzer(
            config.analyzer,
            debug=config.debug,
            verbose=config.verbose,
            facts_config=config.facts,
        )
        analyzer.use_client(client)

    return DFAnalyzerInstance(
        analyzer=analyzer,
        client=client,
        cluster=cluster,
        config=config,
        output=build_output(config.output),
    )


def init_with_hydra(hydra_overrides: List[str]) -> DFAnalyzerInstance:
    """The old name of `init_analyzer`."""
    warnings.warn("init_with_hydra is deprecated, use init_analyzer", FutureWarning, stacklevel=2)
    return init_analyzer(hydra_overrides)
