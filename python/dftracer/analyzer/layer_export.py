"""Write the layers of a preset for the tools that work on the trace itself.

A layer with a `role` becomes one row of a dftracer-utils table: its name, what to call it, the
filter that selects its events in the trace, its role, the layer above it and what to try.
"""

import os
from typing import Dict, List, Optional

from .overrides import ConfigError
from .presets import ResolvedPreset

LAYERS_FILE = os.path.join(".dftracer", "layers.pfw.gz")
SCHEMA = "1"


def layer_rows(preset: ResolvedPreset) -> List[Dict[str, Optional[str]]]:
    layers = {name: layer for name, layer in preset.layers.items() if layer.role is not None}
    names = {role: [n for n, layer in layers.items() if layer.role == role] for role in ("run", "compute", "blocking")}
    if not names["blocking"]:
        raise ConfigError(
            f"preset {preset.name!r} has no layers for the diagnosis: a layer needs a role, and one of them 'blocking'"
        )
    # Without a part of the run to judge, the diagnosis is about the I/O alone and knows no useful work.
    if names["run"] or names["compute"]:
        for role in ("run", "compute"):
            if len(names[role]) != 1:
                has = f"has {len(names[role])} ({', '.join(names[role])})" if names[role] else "has none"
                raise ConfigError(
                    f"the layers can be exported with one layer of role {role!r}; preset {preset.name!r} {has}"
                )

    def parent(name: str) -> Optional[str]:
        above = preset.layers[name].parent
        while above is not None and above not in layers:
            above = preset.layers[above].parent
        return above

    return [
        {
            "name": name,
            "title": layer.title,
            "filter": layer.filter,
            "role": layer.role,
            "parent": parent(name),
            "suggestion": layer.suggestion,
        }
        for name, layer in layers.items()
    ]


def export_layers(preset: ResolvedPreset, trace_path: str) -> str:
    """Write the layers of `preset` next to the traces, where dfdiagnoser looks, and give the path."""
    from dftracer.utils import DataFrame

    rows = layer_rows(preset)
    folder = trace_path if os.path.isdir(trace_path) else os.path.dirname(trace_path)
    path = os.path.join(folder, LAYERS_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table = DataFrame.from_dict({key: [row[key] for row in rows] for key in rows[0]})
    table.write_table(path, name="layers", meta={"schema": SCHEMA, "preset": preset.name}, mode="overwrite")
    return path
