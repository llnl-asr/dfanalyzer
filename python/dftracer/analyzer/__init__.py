"""Analyze DFTracer traces. `init_analyzer` is the entry point.

The names are loaded on first use, so `dfanalyzer --help` does not wait for the analyzer.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any, List

from .utils.warning_utils import filter_warnings

if TYPE_CHECKING:
    from .config import Config as Config
    from .config import load_config as load_config
    from .instance import DFAnalyzerInstance as DFAnalyzerInstance
    from .instance import build_analyzer as build_analyzer
    from .instance import init_analyzer as init_analyzer
    from .instance import init_with_hydra as init_with_hydra
    from .overrides import ConfigError as ConfigError
    from .presets import Preset as Preset

try:
    __version__ = version("dftracer-analyzer")
except PackageNotFoundError:
    __version__ = "unknown"  # package is not installed

filter_warnings()

_MODULE_OF = {
    "Config": "config",
    "ConfigError": "overrides",
    "DFAnalyzerInstance": "instance",
    "Preset": "presets",
    "build_analyzer": "instance",
    "init_analyzer": "instance",
    "init_with_hydra": "instance",
    "load_config": "config",
}


def __getattr__(name: str) -> Any:
    if name not in _MODULE_OF:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = globals()[name] = getattr(import_module(f".{_MODULE_OF[name]}", __name__), name)
    return value


def __dir__() -> List[str]:
    return sorted([*globals(), *_MODULE_OF])
