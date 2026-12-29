"""The `dfanalyzer` and `dfanalyzer-cluster` commands."""

import argparse
import os
import shlex
import signal
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import __version__
from .config import (
    Config,
    ConsoleOutputConfig,
    CSVOutputConfig,
    Setting,
    config_document,
    load_config,
)
from .hydra_compat import translate_override
from .overrides import ConfigError, parse_setting
from .presets import DETECT, Preset, detect_preset, preset_names, resolve_preset
from .utils.yaml_utils import load_yaml

OUTPUT_FORMATS = ("console", "json", "csv", "sqlite", "file")
STARTED_CLUSTERS = ("local", "lsf", "pbs", "slurm")
CLUSTERS = ("auto", "none", *STARTED_CLUSTERS, "external")


def format_config(config: Config) -> str:
    """`config` as YAML that `--config` reads."""
    return yaml.safe_dump(config_document(config), sort_keys=False, width=1000)


def _parser(prog: str, description: str, clusters: Tuple[str, ...]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", metavar="FILE", help="YAML file with settings, such as the config.yaml of a run")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="settings",
        metavar="KEY=VALUE",
        help="change one setting, e.g. --set cluster.cores=32 (repeatable; wins over --config)",
    )
    parser.add_argument("--print-config", action="store_true", help="print the resulting settings as YAML and exit")
    parser.add_argument("--cluster", metavar="KIND", help=f"where the work runs: {', '.join(clusters)}")
    return parser


def _load(args: argparse.Namespace, flags: Dict[str, Optional[str]], default_cluster: str) -> Config:
    """The config of the `--config` file, then of the arguments."""
    given = {key: parse_setting(f"{key}={value}")[1] for key, value in flags.items() if value is not None}
    settings: List[Setting] = [parse_setting(s) for s in args.settings]
    for key, value in settings:
        if key in given and given[key] != value:
            raise ConfigError(f"{key} is given twice, as {given[key]!r} and {value!r}")
    document = None
    if args.config:
        try:
            document = load_yaml(args.config)
        except (OSError, yaml.YAMLError) as e:
            raise ConfigError(f"cannot read --config {args.config}: {e}") from None
        if not isinstance(document, dict):
            raise ConfigError(f"--config {args.config} has no settings")
    config = load_config(
        [*settings, *((k, v) for k, v in given.items() if k != "output.path")], document, default_cluster
    )
    path = given.get("output.path")
    if path is not None:
        if isinstance(config.output, (ConsoleOutputConfig, CSVOutputConfig)):
            raise ConfigError("-o needs --format json, sqlite or file; console and csv take no path")
        config.output.path = path
    return config


def _refuse_bare_settings(values: List[str]) -> None:
    """Older versions took `key=value` without a flag. Say how to write it now."""
    old = [v for v in values if v.startswith("~") or ("=" in v and not os.path.exists(v))]
    if old:
        settings = [translate_override(v) for v in old]
        now = " ".join(f"--set {shlex.quote(s)}" for s in settings)
        raise ConfigError(f"{' '.join(old)}: settings need --set, as in {now}")


def _trace_path(paths: List[str]) -> Optional[str]:
    _refuse_bare_settings(paths)
    if len(paths) > 1:
        raise ConfigError(f"expected one trace folder, got {len(paths)}: {' '.join(paths)}")
    return paths[0] if paths else None


def _print_config(config: Config) -> None:
    if config.preset.extends != DETECT:
        config.preset = Preset(**resolve_preset(config.preset).model_dump(exclude_unset=True))
    print(format_config(config), end="")


def _export_layers(config: Config, trace_path: str) -> str:
    from .layer_export import export_layers

    if not os.path.exists(trace_path):
        raise ConfigError(f"trace folder does not exist: {trace_path}")
    preset = resolve_preset(config.preset, lambda: detect_preset(trace_path, config.analyzer.trace_groups))
    return export_layers(preset, trace_path)


def main() -> None:
    parser = _parser("dfanalyzer", "Analyze the I/O of a DFTracer trace.", CLUSTERS)
    parser.add_argument("paths", nargs="*", metavar="PATH", help="folder of trace files (.pfw, .pfw.gz)")
    parser.add_argument(
        "--preset",
        metavar="NAME|FILE",
        help=f"layers to split the trace into: {', '.join(preset_names())} or a YAML file (default: {DETECT})",
    )
    parser.add_argument("--format", metavar="KIND", help=f"output format: {', '.join(OUTPUT_FORMATS)}")
    parser.add_argument("-o", "--output", metavar="PATH", help="output file (json, sqlite) or folder (file)")
    parser.add_argument("--view-types", metavar="A,B", help="views to compute, e.g. time_range,proc_name")
    parser.add_argument("--time-granularity", metavar="SECONDS", help="width of a time range")
    parser.add_argument("--run-dir", metavar="DIR", help="folder for the log, config.yaml and checkpoints")
    parser.add_argument("--log-level", metavar="LEVEL", help="terminal log: trace, debug, info, warn, error or off")
    parser.add_argument(
        "--export-layers",
        action="store_true",
        help="write the layers of the preset next to the traces, for dfdiagnoser, and exit",
    )
    parser.add_argument("--debug", action="store_true", help="log everything")
    parser.add_argument("--verbose", action="store_true", help="show more information")
    defaults = "\n".join(f"  {line}" for line in format_config(Config()).splitlines())
    parser.epilog = f"settings and their defaults, for --set and --config:\n{defaults}"
    args = parser.parse_intermixed_args()
    try:
        flags = {
            "trace_path": _trace_path(args.paths),
            "preset": args.preset,
            "cluster": args.cluster,
            "output": args.format,
            "output.path": args.output,
            "view_types": f"[{args.view_types}]" if args.view_types is not None else None,
            "analyzer.time_granularity": args.time_granularity,
            "run_dir": args.run_dir,
            "log_level": args.log_level,
            "debug": "true" if args.debug else None,
            "verbose": "true" if args.verbose else None,
        }
        config = _load(args, flags, default_cluster="auto")
        if args.print_config:
            _print_config(config)
            return
        if config.trace_path is None:
            raise ConfigError("the folder of trace files is required")
        if config.preset.extends != DETECT:
            resolve_preset(config.preset)  # report a bad preset before a cluster is started
        if args.export_layers:
            print(f"Wrote {_export_layers(config, config.trace_path)}")
            return
    except ConfigError as e:
        parser.error(str(e))

    # Loaded here so that --help and a wrong argument do not wait for it.
    from .instance import init_analyzer
    from .utils.log_utils import console_block

    dfa = init_analyzer(config, block=console_block)
    # Kept next to the log and the checkpoints, to tell later what they were made with.
    Path(dfa.config.run_dir, "config.yaml").write_text(
        f"# Written by dfanalyzer {__version__}. Repeat the run with: dfanalyzer --config <this file>\n"
        + format_config(dfa.config),
        encoding="utf-8",
    )

    result = dfa.analyze_trace()

    with console_block("Output"):
        dfa.output.handle_result(result=result)

    with console_block("Cluster teardown"):
        dfa.shutdown()


def cluster_main() -> None:
    parser = _parser(
        "dfanalyzer-cluster",
        "Start a Dask cluster and print its address, for dfanalyzer --cluster external.",
        STARTED_CLUSTERS,
    )
    parser.add_argument("bare", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_intermixed_args()
    try:
        _refuse_bare_settings(args.bare)
        config = _load(args, {"cluster": args.cluster}, default_cluster="local")
        if config.cluster.kind not in STARTED_CLUSTERS:
            raise ConfigError(
                f"--cluster {config.cluster.kind} has no scheduler to serve; choose {', '.join(STARTED_CLUSTERS)}"
            )
    except ConfigError as e:
        parser.error(str(e))
    if args.print_config:
        _print_config(config)
        return

    from .cluster import build_cluster

    cluster: Any = build_cluster(config.cluster)
    print(cluster.scheduler.address, flush=True)
    try:
        signal.pause()
    except KeyboardInterrupt:
        print("Shutting down the Dask cluster...")
    finally:
        cluster.close()
        print("Dask cluster is shut down.")
