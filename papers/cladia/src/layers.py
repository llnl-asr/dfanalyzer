"""Assign trace events to Cladia layers using a layer map (configs/layers.yaml)."""
from pathlib import Path

import yaml

DEFAULT_LAYER_MAP = Path(__file__).resolve().parents[1] / "configs" / "layers.yaml"

# Short keys used in the metric names (act_F, un_ITEM, s_posix, ...).
KEYS = {
    "compute": "C",
    "fetch": "F",
    "epoch": "EP",
    "item": "ITEM",
    "read_decode": "RD",
    "posix_read": "RP",
    "posix_write": "RPW",
    "checkpoint": "CK",
    "ignore": None,
}


def _as_list(v):
    return list(v) if isinstance(v, (list, tuple)) else [v]


class Rule:
    def __init__(self, key, spec):
        unknown = set(spec) - {"cat", "name", "name_suffix", "name_not_suffix", "min_dur"}
        if unknown:
            raise ValueError(f"unknown rule fields {sorted(unknown)} in {spec}")
        self.key = key
        self.cat = spec.get("cat")
        self.names = set(_as_list(spec["name"])) if "name" in spec else None
        self.suffix = spec.get("name_suffix")
        self.not_suffix = tuple(_as_list(spec["name_not_suffix"])) if "name_not_suffix" in spec else None
        self.min_dur = spec.get("min_dur")

    def matches_name(self, name, cat):
        if self.cat is not None and cat != self.cat:
            return False
        if self.names is not None and name not in self.names:
            return False
        if self.suffix is not None and not name.endswith(self.suffix):
            return False
        if self.not_suffix is not None and name.endswith(self.not_suffix):
            return False
        return True


class LayerMap:
    """Classifies events by (name, cat, dur). Results are cached per (name, cat)."""

    def __init__(self, path=DEFAULT_LAYER_MAP):
        spec = yaml.safe_load(Path(path).read_text())["layers"]
        self.rules = []
        for layer, rules in spec.items():
            if layer not in KEYS:
                raise ValueError(f"unknown layer {layer!r} in {path}; known: {sorted(KEYS)}")
            self.rules += [Rule(KEYS[layer], r) for r in rules]
        self._cache = {}

    def _candidates(self, name, cat):
        # Rules that match on name and cat, in order, up to the first one without a duration test.
        out = []
        for r in self.rules:
            if r.matches_name(name, cat):
                out.append((r.key, r.min_dur))
                if r.min_dur is None:
                    break
        return tuple(out)

    def classify(self, name, cat, dur):
        """Short layer key (see KEYS) or None."""
        cands = self._cache.get((name, cat))
        if cands is None:
            cands = self._cache[(name, cat)] = self._candidates(name, cat)
        for key, min_dur in cands:
            if min_dur is None or dur > min_dur:
                return key
        return None
