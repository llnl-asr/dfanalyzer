"""Set up an analysis from a `Config`."""

from __future__ import annotations

import copy
import structlog
import warnings
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Union, cast

from .analyzer import Analyzer
from .cluster import ExternalCluster, build_cluster, connect_cluster
from .config import Config, Setting, load_config
from .dftracer import DFTracerAnalyzer
from .hydra_compat import translate_overrides
from .output import Output, build_output
from .overrides import ConfigError
from .presets import Preset, detect_preset, resolve_preset
from .types import ViewType
from .utils.log_utils import configure_library_logging, configure_logging, log_block

if TYPE_CHECKING:
    from .cluster import ClientType, ClusterType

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
            exclude_characteristics=self.config.exclude_characteristics,
            extra_columns=extra_columns,
            extra_columns_fn=extra_columns_fn,
            logical_view_types=self.config.logical_view_types,
            metric_boundaries=copy.deepcopy(self.config.metric_boundaries),
            trace_path=self.config.trace_path,
            unoverlapped_posix_only=self.config.unoverlapped_posix_only,
            view_types=view_types or cast(List[ViewType], self.config.view_types),
        )

    def shutdown(self):
        """Shutdown the Dask client and cluster."""
        self.client.close()
        if not isinstance(self.cluster, ExternalCluster):
            self.cluster.close()


def build_analyzer(config: Config) -> Analyzer:
    """The analyzer `config` describes. Reads the trace index when the preset depends on the trace."""
    trace_path = config.trace_path
    trace_groups = config.analyzer.trace_groups
    # Without a trace there is nothing to detect, as in a notebook that passes the path later.
    detect = (lambda: detect_preset(trace_path, trace_groups)) if trace_path else (lambda: "posix")
    preset = Preset(**resolve_preset(config.preset, detect).model_dump(exclude_unset=True))
    settings = config.analyzer.model_dump(exclude={"kind", "checkpoint_dir"})
    return DFTracerAnalyzer(
        preset=preset,
        checkpoint_dir=config.analyzer.checkpoint_dir or f"{config.run_dir}/checkpoints",
        debug=config.debug,
        verbose=config.verbose,
        facts_config=config.facts,
        **settings,
    )


def init_analyzer(
    config: Union[Config, Iterable[Setting]] = (),
    block: Callable[[str], AbstractContextManager] = log_block,
) -> DFAnalyzerInstance:
    """Set up logging, the cluster, the analyzer and the output.

    `config` is a `Config`, or settings as the command line takes with `--set`, such as
    `["preset=ai", "trace_path=/path/to/traces"]`. `block` reports the setup steps.
    """
    if isinstance(config, str):
        raise TypeError("config must be a Config or a list of settings, not one string")
    config = config.model_copy(deep=True) if isinstance(config, Config) else load_config(list(config))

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
        analyzer = build_analyzer(config)
        analyzer.use_client(client)
        config.preset = Preset(**analyzer.preset.model_dump(exclude_unset=True))

    return DFAnalyzerInstance(
        analyzer=analyzer,
        client=client,
        cluster=cluster,
        config=config,
        output=build_output(config.output, config.run_dir),
    )


def init_with_hydra(hydra_overrides: List[str]) -> DFAnalyzerInstance:
    """The old name of `init_analyzer`. Takes the overrides as Hydra did, such as `analyzer/preset=ai`."""
    warnings.warn("init_with_hydra is deprecated, use init_analyzer", FutureWarning, stacklevel=2)
    return init_analyzer(translate_overrides(hydra_overrides))
