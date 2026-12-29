"""Apply `key=value` overrides to a tree of config dataclasses.

The dataclass annotations are the schema: pydantic converts every value to the type of the field it
is assigned to, and anything that does not fit raises `ConfigError` with the key that caused it.

    group=option      replace a config group, e.g. ``cluster=slurm`` or ``analyzer/preset=ai``
    a.b.c=value       set a field, or an existing key of a dict field
    +a.b.c=value      also add a new key to a dict field, or to the `extra` of a config that has one
    ~a.b.c            remove a key of a dict field

Values are plain text, ``null``, ``[a, b]`` or ``{k: v}``; quote text that has one of ``,[]{}:``
inside a list or dict. Groups are applied before fields, whatever the order given.
"""

import argparse
import copy
import dataclasses as dc
import difflib
import re
import typing
import yaml
from pydantic import TypeAdapter, ValidationError
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, TypeVar

T = TypeVar("T")
# group path -> option name -> config dataclass
Groups = Mapping[str, Mapping[str, type]]

_KEY = re.compile(r"(?P<op>\+\+|\+|~)?(?P<key>[A-Za-z_][\w./-]*)(?:=(?P<value>.*))?", re.DOTALL)
_ESCAPED = re.compile(r"\\([\\()\[\]{}:=, \t])")


class ConfigError(ValueError):
    """An override or config value that cannot be used. The message is meant for the user."""


class _Bare(str):
    """Text that was not quoted, so a field without a type may read it as a number or a bool."""


class _ValueParser:
    """Parses one override value into nested lists and dicts of text."""

    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def parse(self) -> Any:
        value = self._value(stop="")
        self._skip_space()
        if self.pos != len(self.text):
            raise ConfigError(f"unexpected {self.text[self.pos :]!r}")
        return value

    def _skip_space(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def _peek(self) -> str:
        self._skip_space()
        return self.text[self.pos : self.pos + 1]

    def _value(self, stop: str) -> Any:
        char = self._peek()
        if char == "[":
            return self._items("]", lambda: self._value(stop=",]"))
        if char == "{":
            return dict(self._items("}", self._pair))
        if char and char in "'\"":
            return self._quoted(char)
        return self._bare(stop)

    def _items(self, close: str, item: typing.Callable[[], Any]) -> List[Any]:
        self.pos += 1
        items: List[Any] = []
        if self._peek() == close:
            self.pos += 1
            return items
        while True:
            items.append(item())
            char = self._peek()
            self.pos += 1
            if char == close:
                return items
            if char != ",":
                raise ConfigError(f"expected ',' or {close!r} in {self.text!r}")

    def _pair(self) -> Tuple[str, Any]:
        key = self._value(stop=":,}")
        if not isinstance(key, str) or self._peek() != ":":
            raise ConfigError(f"expected 'key: value' in {self.text!r}")
        self.pos += 1
        return str(key), self._value(stop=",}")

    def _quoted(self, quote: str) -> str:
        out = []
        self.pos += 1
        while self.pos < len(self.text):
            char = self.text[self.pos]
            self.pos += 1
            if char == quote:
                return "".join(out)
            if char == "\\" and self.text[self.pos : self.pos + 1] in (quote, "\\"):
                char = self.text[self.pos]
                self.pos += 1
            out.append(char)
        raise ConfigError(f"missing closing {quote} in {self.text!r}")

    def _bare(self, stop: str) -> Any:
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] not in stop:
            self.pos += 2 if self.text[self.pos] == "\\" else 1
        text = self.text[start : self.pos].strip()
        if stop and not text:
            raise ConfigError(f"empty item in {self.text!r}")
        return _bare_text(text)


def _bare_text(text: str) -> Optional[_Bare]:
    return None if text.lower() == "null" else _Bare(_ESCAPED.sub(r"\1", text))


def _infer(value: Any) -> Any:
    """`value` with the text that no field type has converted read as a number or a bool, if it is one."""
    if isinstance(value, list):
        return [_infer(v) for v in value]
    if isinstance(value, dict):
        return {k: _infer(v) for k, v in value.items()}
    if not isinstance(value, _Bare):
        return value
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    for number in (int, float):
        try:
            return number(value)
        except ValueError:
            pass
    return str(value)


def _parse_value(text: str, tp: Any) -> Any:
    """Parse `text` and convert it to the type `tp`."""
    if "${" in text:
        raise ConfigError("${...} is not supported; let the shell expand variables")
    if tp in (str, Optional[str]) and text.strip()[:1] not in ("'", '"'):
        # A path may hold any character, so nothing but the escapes is special here.
        value: Any = _bare_text(text.strip())
    else:
        value = _ValueParser(text).parse()
    try:
        return _infer(TypeAdapter(tp).validate_python(value))
    except ValidationError as e:
        # "Input should be a valid integer, unable to parse ..." -> "expected a valid integer"
        expected = e.errors()[0]["msg"].replace("Input should be", "expected").split(", unable")[0]
        raise ConfigError(f"{expected}, got {text!r}") from None


def _unknown(kind: str, name: str, known: Iterable[str]) -> ConfigError:
    known = sorted(known)
    close = difflib.get_close_matches(name, known, n=1)
    hint = f"did you mean {close[0]!r}?" if close else f"choose from: {', '.join(known) or 'none'}"
    return ConfigError(f"unknown {kind} {name!r}; {hint}")


def field_types(config: Any) -> Dict[str, Any]:
    """The resolved annotation of each field of a config dataclass or instance."""
    cls = config if isinstance(config, type) else type(config)
    hints = typing.get_type_hints(cls, include_extras=True)
    return {f.name: hints[f.name] for f in dc.fields(cls)}


def _dict_value_type(tp: Any) -> Any:
    """The value type of `Dict[str, V]` or `Optional[Dict[str, V]]`, Any for other types."""
    for candidate in (tp, *typing.get_args(tp)):
        if typing.get_origin(candidate) is dict:
            return typing.get_args(candidate)[1]
    return Any


def _set_group(config: Any, group: str, option: str, groups: Groups) -> None:
    options = groups[group]
    if option not in options:
        raise _unknown(f"{group} option", option, options)
    *parents, name = group.split("/")
    for parent in parents:
        config = getattr(config, parent)
    setattr(config, name, options[option]())


def _set_field(config: Any, op: str, key: str, text: str, groups: Groups) -> None:
    if key.replace(".", "/") in groups:
        raise ConfigError(f"{key} is a config group; use {key.replace('.', '/')}=<option>")
    *parents, name = key.split(".")
    node, tp = config, None
    for depth, part in enumerate(parents):
        if dc.is_dataclass(node):
            types = field_types(node)
            if part not in types:
                raise _unknown("key", part, types)
            node, tp = getattr(node, part), types[part]
        elif isinstance(node, dict):
            if part not in node:
                raise _unknown("key", part, node)
            node, tp = node[part], _dict_value_type(tp)
        if node is None:
            path = ".".join(parents[: depth + 1])
            group = path.replace(".", "/")
            hint = f"choose one with {group}=<option> first" if group in groups else "set it as a whole"
            raise ConfigError(f"{path} is not set; {hint}")

    if dc.is_dataclass(node):
        types = field_types(node)
        if name in types and name != "extra":
            if op == "~":
                raise ConfigError("~ removes a key of a dict; a config field can only be set")
            section = getattr(node, name)
            if dc.is_dataclass(section):
                raise ConfigError(f"{key} is a section; set one of its fields: {', '.join(field_types(section))}")
            setattr(node, name, _parse_value(text, types[name]))
            return
        if "extra" not in types or not op:
            hint = f"; use +{key}=... to pass it through" if "extra" in types else ""
            raise ConfigError(f"{_unknown('key', name, set(types) - {'extra'})}{hint}")
        node, tp = getattr(node, "extra"), types["extra"]
    if not isinstance(node, dict):
        raise ConfigError(f"{'.'.join(parents)} has no keys")
    if op in ("", "~") and name not in node:
        raise ConfigError(f"{_unknown('key', name, node)}" + ("" if op else f"; use +{key}=... to add it"))
    if op == "~":
        del node[name]
    else:
        node[name] = _parse_value(text, _dict_value_type(tp))


def apply_overrides(config: T, overrides: Iterable[str], groups: Groups) -> T:
    """A copy of `config` with `overrides` applied. Raises `ConfigError` naming the bad override."""
    config = copy.deepcopy(config)
    fields = []
    chosen = []
    for override in overrides:
        match = _KEY.fullmatch(override)
        if not match or (match["value"] is None) != (match["op"] == "~"):
            raise ConfigError(f"{override!r}: expected key=value (or ~key to remove a dict key)")
        op, key, value = match["op"] or "", match["key"], match["value"] or ""
        if key in groups:
            if op == "~":
                raise ConfigError(f"{override!r}: a config group cannot be removed")
            chosen.append((key, value.strip(), override))
        elif "/" in key:
            raise ConfigError(f"{override!r}: {_unknown('config group', key, groups)}")
        else:
            fields.append((op, key, value, override))
    # Outer groups first, so that `analyzer/preset=ai analyzer=dftracer` keeps the preset.
    for key, option, override in sorted(chosen, key=lambda c: c[0].count("/")):
        try:
            _set_group(config, key, option, groups)
        except ConfigError as e:
            raise ConfigError(f"{override!r}: {e}") from None
    for op, key, value, override in fields:
        try:
            _set_field(config, op, key, value, groups)
        except ConfigError as e:
            raise ConfigError(f"{override!r}: {e}") from None
    return config


def format_config(config: Any, groups: Groups) -> str:
    """`config` as YAML, with the option chosen for each group in a comment at the top."""
    lines = []
    for group, options in groups.items():
        node = config
        for part in group.split("/"):
            node = getattr(node, part)
        lines += [f"# {group}={name}\n" for name, option in options.items() if type(node) is option]
    return "".join(lines) + yaml.safe_dump(dc.asdict(config), sort_keys=False, width=1000)


def add_config_arguments(parser: argparse.ArgumentParser, defaults: Any, groups: Groups) -> None:
    """Add the `key=value` arguments to `parser`, and list what they can set in its help."""
    width = max(map(len, groups))
    options = "\n".join(f"  {group:<{width}}  {', '.join(names)}" for group, names in groups.items())
    config = "\n".join(f"  {line}" for line in format_config(defaults, groups).splitlines())
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = (
        f"config groups (group=option):\n{options}\n\n"
        f"defaults (override any with key.subkey=value, add a dict key with +key.subkey=value):\n{config}"
    )
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="config overrides, see below")
    parser.add_argument("--print-config", action="store_true", help="print the resulting config and exit")
