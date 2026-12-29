"""The overrides of the versions that used Hydra, as settings of this one.

Only the deprecated `init_with_hydra` accepts them. The command line uses this to say what to type.
"""

import re
from typing import Iterable, List

from .config import AutoClusterConfig, ExternalClusterConfig, LSFClusterConfig
from .overrides import ConfigError

_RUN_DIR_KEYS = ("hydra.run.dir", "hydra.runtime.output_dir")
_RENAMED = {
    **dict.fromkeys(_RUN_DIR_KEYS, "run_dir"),
    "analyzer/preset": "preset",
    "output.file_path": "output.path",
    "output.run_db_path": "output.path",
}
_PRESET_KEYS = {
    "async_layers": "preset.layers.<layer>.is_async",
    "auto_layers_by_category": "preset.discover_layers",
    "derived_metrics": "preset.layers.<layer>.metrics",
    "layer_defs": "preset.layers.<layer>.where",
    "layer_deps": "preset.layers.<layer>.parent",
    "size_derived_metrics": "preset.layers.<layer>.size_metrics",
    "size_layers": "preset.layers.<layer>.sizes",
}
_CLUSTER_FIELDS = {
    name for model in (AutoClusterConfig, ExternalClusterConfig, LSFClusterConfig) for name in model.model_fields
}


def translate_override(override: str) -> str:
    """The `key=value` setting for `override`, which may be `+key=value`, `~key` or have an old key."""
    key, equals, value = override.lstrip("+~").partition("=")
    if override.startswith("~"):
        equals, value = "=", "null"
    if key in _RENAMED:
        key = _RENAMED[key]
    elif key.startswith(("hydra.", "hydra/")):
        raise ConfigError(f"{override!r}: dfanalyzer no longer uses Hydra; the run directory is set with run_dir")
    elif key.startswith("analyzer.preset."):
        key = key[len("analyzer.") :]
        field = key.split(".")[1]
        if field in _PRESET_KEYS:
            raise ConfigError(f"{override!r}: presets are now defined per layer; use {_PRESET_KEYS[field]}")
    elif override.startswith("+") and re.fullmatch(r"cluster\.\w+", key):
        name = key[len("cluster.") :]
        if name not in _CLUSTER_FIELDS:
            key = f"cluster.extra.{name}"
    return f"{key}{equals}{value}"


def translate_overrides(overrides: Iterable[str]) -> List[str]:
    overrides = list(overrides)
    run_dirs = {value for key, _, value in (o.lstrip("+").partition("=") for o in overrides) if key in _RUN_DIR_KEYS}
    if len(run_dirs) > 1:
        raise ConfigError(f"{' and '.join(_RUN_DIR_KEYS)} differ; set one directory with run_dir")
    return [translate_override(o) for o in overrides]
