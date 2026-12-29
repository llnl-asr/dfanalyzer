import re
from typing import Any, Dict

import yaml
from yaml.constructor import ConstructorError
from yaml.resolver import BaseResolver


class _Loader(yaml.SafeLoader):
    """`SafeLoader` that refuses duplicate keys, which YAML forbids and PyYAML ignores."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> Dict[Any, Any]:
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == BaseResolver.DEFAULT_SCALAR_TAG:
                if key_node.value in seen:
                    raise ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found duplicate key {key_node.value}",
                        key_node.start_mark,
                    )
                seen.add(key_node.value)
        return super().construct_mapping(node, deep=deep)


# PyYAML follows YAML 1.1, which reads `1e-9` as text and `2026-01-02` as a date.
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float", re.compile(r"[-+]?[0-9]+(\.[0-9]*)?[eE][-+]?[0-9]+$"), list("-+0123456789")
)
_Loader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:timestamp"]
    for first, resolvers in _Loader.yaml_implicit_resolvers.items()
}


def load_yaml(path: str) -> Dict[str, Any]:
    """The mapping in the YAML file at `path`, empty for an empty file."""
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_Loader) or {}
