from collections.abc import Iterable

import structlog
from dftracer.utils.trace import TraceViewer

from ..config import PRESET_CONFIGS, AnalyzerPresetConfig, AnalyzerPresetConfigPOSIX, Config
from ..traces.index import TraceIndex

logger = structlog.get_logger()

AI_CATEGORIES = frozenset({"ai_root", "pipeline"})
DLIO_CATEGORIES = frozenset({"reader", "data_loader", "checkpoint", "ai_framework", "dlio_benchmark"})
POSIX_CATEGORIES = frozenset({"posix", "stdio"})


def classify_categories(categories: Iterable[str]) -> str:
    cats = {c.lower() for c in categories}
    if cats & AI_CATEGORIES:
        return "ai"
    if cats & DLIO_CATEGORIES:
        return "dlio"
    if cats & POSIX_CATEGORIES:
        return "posix"
    return "auto"


def detect_preset(trace_path: str, trace_groups: list[str] | None = None) -> str:
    index = TraceIndex.resolve(trace_path, trace_groups)
    files = index.trace_files()
    if not files:
        raise FileNotFoundError("No matching .pfw.gz files found.")
    viewer = TraceViewer(files, index_dir=index.index_dir)
    categories = [str(c) for c in viewer.unique("cat").collect()["cat"].dropna().to_list()]
    name = classify_categories(categories)
    logger.info("Detected analyzer preset", preset=name, categories=sorted(set(categories)))
    return name


def choose_preset(config: Config) -> AnalyzerPresetConfig:
    """The preset set in `config`, else the one that fits the trace, else posix when there is no trace."""
    if config.analyzer.preset is not None:
        return config.analyzer.preset
    if config.trace_path is None:
        return AnalyzerPresetConfigPOSIX()
    trace_groups = getattr(config.analyzer, "trace_groups", None)
    return PRESET_CONFIGS[detect_preset(config.trace_path, trace_groups)]()
