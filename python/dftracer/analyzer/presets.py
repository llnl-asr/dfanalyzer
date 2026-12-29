"""Presets: the layers that the events of a trace are split into, and what is measured in each.

A preset is a YAML file with the fields of `Preset`. The ones in ``configs/presets`` are named by
their file name, any other one by its path. A preset can extend another and give only what differs.
"""

import re
import tokenize
from pathlib import Path
from pydantic import field_validator, model_validator
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Tuple

from .frames.expr_syntax import check_expression
from .overrides import ConfigError, ConfigModel, unknown, validate
from .utils.yaml_utils import load_yaml

PRESET_DIR = Path(__file__).resolve().parent / "configs" / "presets"
# Extending this name means extending the packaged preset that fits the trace.
DETECT = "detect"

AI_CATEGORIES = frozenset({"ai_root", "pipeline"})
DLIO_CATEGORIES = frozenset({"reader", "data_loader", "checkpoint", "ai_framework", "dlio_benchmark"})
POSIX_CATEGORIES = frozenset({"posix", "stdio"})

# The metrics of a layer with `io: true`, and those of them that have a size.
IO_METRICS = {
    "data": "io_cat == 1 or io_cat == 2",
    "read": "io_cat == 1",
    "write": "io_cat == 2",
    "metadata": "io_cat == 3",
    "close": 'io_cat == 3 and func_name.str.contains("close") and ~func_name.str.contains("dir")',
    "open": 'io_cat == 3 and func_name.str.contains("open") and ~func_name.str.contains("dir")',
    "seek": 'io_cat == 3 and func_name.str.contains("seek")',
    "stat": 'io_cat == 3 and func_name.str.contains("stat")',
    "other": "io_cat == 6",
    "sync": "io_cat == 7",
}
IO_SIZE_METRICS = ("data", "read", "write")

LOGICAL_VIEWS: Dict[str, Dict[str, Optional[str]]] = {
    "file_name": {
        "file_dir": None,
        "file_pattern": None,
    },
    "proc_name": {
        "host_name": 'proc_name.str.split("#").str[1]',
        "proc_id": 'proc_name.str.split("#").str[2]',
        "thread_id": 'proc_name.str.split("#").str[3]',
    },
}


def _check(expression: Optional[str]) -> None:
    if expression is not None:
        try:
            check_expression(expression)
        except (SyntaxError, ValueError, tokenize.TokenError) as e:
            raise ConfigError(f"cannot parse {expression!r}: {e}") from None


class PresetLayer(ConfigModel):
    # Condition that the events of the layer match, as in `DataFrame.query`. None matches every event.
    where: Optional[str] = None
    # Layer that this one is part of. Its times are also given as fractions of the parent's.
    parent: Optional[str] = None
    # Runs next to the `compute` layer, so the time that compute does not cover is given too.
    is_async: bool = False
    # Has sizes and the metrics in `IO_METRICS`.
    io: bool = False
    # Has sizes. Always so with `io`.
    sizes: bool = False
    # Metric name -> condition that its events match. None removes a metric of the extended preset.
    metrics: Dict[str, Optional[str]] = {}
    # Names in `metrics` that have a size too.
    size_metrics: List[str] = []
    # False for a layer that only the diagnosis needs: it is exported, and nothing is measured in it.
    measured: bool = True

    # The rest is for the tools that read the exported layers, such as dfdiagnoser.
    # What the events do to the application: `run` is the part to judge, `step` one step of it and
    # `compute` the useful work. `blocking` events stop the application, and `background` ones only
    # matter while the layer above them is blocking. None leaves the layer out of the export.
    role: Optional[Literal["run", "step", "compute", "blocking", "background"]] = None
    # What to call a problem in this layer.
    title: Optional[str] = None
    # The events of the layer as a dftracer-utils filter on the trace. `where` cannot be used for that:
    # it is in pandas syntax and reads columns that the analyzer adds, such as the `_reader` categories.
    filter: Optional[str] = None
    # What to try when this layer costs time.
    suggestion: Optional[str] = None

    @field_validator("where")
    @classmethod
    def _check_where(cls, where: Optional[str]) -> Optional[str]:
        _check(where)
        return where

    @field_validator("metrics")
    @classmethod
    def _check_metrics(cls, metrics: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
        for expression in metrics.values():
            _check(expression)
        return metrics

    @property
    def has_sizes(self) -> bool:
        return self.io or self.sizes

    @property
    def all_metrics(self) -> Dict[str, str]:
        metrics = {**(IO_METRICS if self.io else {}), **self.metrics}
        return {name: condition for name, condition in metrics.items() if condition is not None}

    @property
    def all_size_metrics(self) -> List[str]:
        names = [*(IO_SIZE_METRICS if self.io else ()), *self.size_metrics]
        return [name for name in names if name in self.all_metrics]


class ResolvedPreset(ConfigModel):
    """A preset that extends nothing: what an analyzer works with."""

    name: str = ""
    # The first layer is the boundary: the times of all layers are given as fractions of its time.
    layers: Dict[str, PresetLayer]
    # Replace the layers with one per `cat` in the trace.
    discover_layers: bool = False
    # View type -> views derived from it, each with the expression of its key.
    logical_views: Dict[str, Dict[str, Optional[str]]] = LOGICAL_VIEWS
    # View type -> metric name -> expression over the columns of the final view.
    additional_metrics: Dict[str, Dict[str, str]] = {}

    @model_validator(mode="after")
    def _check_layers(self) -> "ResolvedPreset":
        if not self.layers:
            raise ConfigError("a preset needs at least one layer")
        for name, layer in self.layers.items():
            if not re.fullmatch(r"[a-z0-9_]+", name):
                raise ConfigError(f"layer name {name!r} may only have lowercase letters, digits and _")
            seen = [name]
            while layer.parent is not None:
                if layer.parent not in self.layers:
                    raise ConfigError(
                        f"layer {seen[-1]!r}: {unknown('parent', layer.parent, set(self.layers) - {seen[-1]})}"
                    )
                if layer.parent in seen:
                    raise ConfigError(f"layer {name!r} is its own ancestor: {' -> '.join([*seen, layer.parent])}")
                seen.append(layer.parent)
                layer = self.layers[layer.parent]
        if not self.measured_layers:
            raise ConfigError("a preset needs at least one measured layer")
        for name, layer in self.layers.items():
            if layer.measured and layer.parent is not None and not self.layers[layer.parent].measured:
                raise ConfigError(f"layer {name!r}: its parent {layer.parent!r} is not measured")
            missing = [field for field in ("title", "filter") if not getattr(layer, field)]
            if layer.role is not None and missing:
                raise ConfigError(f"layer {name!r}: a layer with a role needs a {' and a '.join(missing)}")
        return self

    @property
    def measured_layers(self) -> Dict[str, PresetLayer]:
        return {name: layer for name, layer in self.layers.items() if layer.measured}


class Preset(ConfigModel):
    """A preset as written in a file or a config: complete, or the changes to the one it `extends`."""

    # Name or path of a preset, or "detect" for the one that fits the trace.
    extends: Optional[str] = None
    name: str = ""
    # The fields given for a layer replace those of the extended preset. None removes the layer.
    layers: Dict[str, Optional[PresetLayer]] = {}
    discover_layers: bool = False
    # Replaces the extended preset's per view type. None removes a view type.
    logical_views: Dict[str, Optional[Dict[str, Optional[str]]]] = {}
    additional_metrics: Dict[str, Optional[Dict[str, str]]] = {}


def preset_names() -> List[str]:
    return sorted(path.stem for path in PRESET_DIR.glob("*.yaml"))


def _find(name: str, folder: Path) -> Path:
    if "/" in name or name.endswith((".yaml", ".yml")):
        path = (folder / Path(name).expanduser()).resolve()
        if not path.is_file():
            raise ConfigError(f"preset file does not exist: {path}")
        return path
    if name not in preset_names():
        raise ConfigError(unknown("preset", name, [*preset_names(), DETECT]) + " Name a file with its .yaml path.")
    return PRESET_DIR / f"{name}.yaml"


def _merge_layer(base: Optional[Dict[str, Any]], changes: Dict[str, Any], name: str) -> Dict[str, Any]:
    if base is None:
        if "where" not in changes and changes.get("measured", True):
            raise ConfigError(f"new layer {name!r} needs `where` (null to match every event)")
        return changes
    metrics = {**base.get("metrics", {}), **changes.get("metrics", {})}
    return {**base, **changes, **({"metrics": metrics} if metrics else {})}


def _flatten(preset: Preset, detect: Optional[Callable[[], str]], folder: Path, seen: Tuple[Path, ...]) -> Dict:
    """The fields of `preset` on top of those of the presets that it extends."""
    fields = preset.model_dump(exclude_unset=True, exclude={"extends"})
    base: Dict[str, Any] = {}
    if preset.extends is not None:
        name = preset.extends
        if name == DETECT:
            if detect is None:
                raise ConfigError("the preset depends on the trace, and there is no trace here")
            name = detect()
        path = _find(name, folder)
        if path in seen:
            raise ConfigError(f"preset {path} extends itself")
        try:
            base = _flatten(validate(Preset, load_yaml(str(path))), detect, path.parent, (*seen, path))
        except ConfigError as e:
            raise ConfigError(f"{path.name}: {e}") from None
        base["name"] = path.stem

    layers = dict(base.get("layers", {}))
    for name, changes in fields.pop("layers", {}).items():
        if changes is not None:
            layers[name] = _merge_layer(layers.get(name), changes, name)
        elif layers.pop(name, None) is None:
            raise ConfigError(f"cannot remove layer: {unknown('layer', name, layers)}")
    merged = {**base, "layers": layers}
    for key, default in (("logical_views", LOGICAL_VIEWS), ("additional_metrics", {})):
        if key in fields:
            values = {**base.get(key, default), **fields.pop(key)}
            merged[key] = {k: v for k, v in values.items() if v is not None}
    return {**merged, **fields}


def resolve_preset(preset: Preset, detect: Optional[Callable[[], str]] = None) -> ResolvedPreset:
    """`preset` with everything it extends filled in. `detect` names the one that fits the trace."""
    return validate(ResolvedPreset, _flatten(preset, detect, Path.cwd(), ()))


def classify_categories(categories: Iterable[str]) -> str:
    cats = {c.lower() for c in categories}
    if cats & AI_CATEGORIES:
        return "ai"
    if cats & DLIO_CATEGORIES:
        return "dlio"
    if cats & POSIX_CATEGORIES:
        return "posix"
    return "auto"


def detect_preset(trace_path: str, trace_groups: Optional[List[str]] = None) -> str:
    """The packaged preset that fits the `cat` values of the trace, read from its index."""
    import structlog
    from dftracer.utils.trace import TraceViewer

    from .traces.index import TraceIndex

    index = TraceIndex.resolve(trace_path, trace_groups)
    files = index.trace_files()
    if not files:
        raise FileNotFoundError("No matching .pfw.gz files found.")
    viewer = TraceViewer(files, index_dir=index.index_dir)
    categories = [str(c) for c in viewer.unique("cat").collect()["cat"].dropna().to_list()]
    name = classify_categories(categories)
    structlog.get_logger().info("Detected analyzer preset", preset=name, categories=sorted(set(categories)))
    return name
