"""Build config models from YAML documents and `key=value` settings.

A config is first a plain nested dict, the document: a YAML file gives one, and each setting changes
one key of it. pydantic then turns the document into a model, so files, settings and Python code are
all checked by the same types. `ConfigError` has the message for the user when that fails.

The value of a setting is plain text, ``null``, ``[a, b]`` or ``{k: v}``. Quote text that has one of
``,[]{}:`` inside a list or dict, or that starts with ``[``, ``{`` or a quote.
"""

import difflib
import re
import typing
from pydantic import AfterValidator, BaseModel, ConfigDict, ValidationError
from typing import Annotated, Any, Callable, Dict, Iterable, List, Mapping, Tuple, Type, TypeVar

M = TypeVar("M", bound=BaseModel)
Document = Dict[str, Any]

_KEY = re.compile(r"[A-Za-z_][\w-]*(\.[\w-]+)*")
_ESCAPED = re.compile(r"\\([\\()\[\]{}:=, \t])")


class ConfigError(ValueError):
    """A config that cannot be used. The message is meant for the user."""


class ConfigModel(BaseModel):
    """Checked when it is made and when a field is set; unknown fields are refused."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class _Bare(str):
    """Text that was not quoted, so an `Untyped` field may read it as a number or a bool."""


def _infer(value: Any) -> Any:
    if isinstance(value, list):
        return [_infer(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _infer(v) for k, v in value.items()}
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


# A field that takes anything. Text of a setting that looks like a number or a bool becomes one.
Untyped = Annotated[Any, AfterValidator(_infer)]


class _ValueParser:
    """Parses the value of one setting into nested lists and dicts of text."""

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

    def _items(self, close: str, item: Callable[[], Any]) -> List[Any]:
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
        return None if text.lower() == "null" else _Bare(_ESCAPED.sub(r"\1", text))


def parse_setting(text: str) -> Tuple[str, Any]:
    """The key and the parsed value of `key=value`."""
    key, equals, value = text.partition("=")
    if not equals or not _KEY.fullmatch(key):
        raise ConfigError(f"{text!r}: expected key=value")
    if "${" in value:
        raise ConfigError(f"{text!r}: ${{...}} is not supported; let the shell expand variables")
    try:
        return key, _ValueParser(value).parse()
    except ConfigError as e:
        raise ConfigError(f"{text!r}: {e}") from None


def set_value(document: Document, key: str, value: Any) -> None:
    """Set the dotted `key` of `document`, making the dicts on the way to it."""
    *parents, name = key.split(".")
    for depth, part in enumerate(parents):
        document = document.setdefault(part, {})
        if not isinstance(document, dict):
            raise ConfigError(f"{key}: {'.'.join(parents[: depth + 1])} has no keys")
    document[name] = value


def unknown(kind: str, name: str, known: Iterable[str]) -> str:
    """The message for a `name` that is not in `known`."""
    known = sorted(known)
    close = difflib.get_close_matches(name, known, n=1)
    return f"unknown {kind} {name!r}; " + (
        f"did you mean {close[0]!r}?" if close else f"choose from: {', '.join(known)}"
    )


def _members(annotation: Any) -> List[Any]:
    """The types in `annotation`, without the `Annotated`, `Optional` and `Union` around them."""
    if typing.get_origin(annotation) is Annotated:
        return _members(typing.get_args(annotation)[0])
    if type(None) in typing.get_args(annotation) or typing.get_origin(annotation) is typing.Union:
        return [m for arg in typing.get_args(annotation) for m in _members(arg)]
    return [annotation]


def _locate(model: Type[BaseModel], loc: Tuple[Any, ...]) -> Tuple[str, List[str]]:
    """The dotted key of an error location of pydantic, and the fields next to that key."""
    nodes: List[Any] = [model]
    path: List[str] = []
    siblings: List[str] = []
    for part in loc:
        models = [n for n in nodes if isinstance(n, type) and issubclass(n, BaseModel)]
        tagged = [m for m in models if "kind" in m.model_fields and m.model_fields["kind"].default == part]
        if len(models) > 1 and tagged:
            nodes = tagged  # pydantic adds the `kind` it chose to the location
            continue
        path.append(str(part))
        siblings = [name for m in models for name in m.model_fields]
        nodes = [
            member
            for n in nodes
            for annotation in (
                [n.model_fields[part].annotation]
                if n in models and part in n.model_fields
                else typing.get_args(n)[-1:]
            )
            for member in _members(annotation)
        ]
    return ".".join(path), siblings


def _message(model: Type[BaseModel], error: Mapping[str, Any]) -> str:
    key, siblings = _locate(model, error["loc"])
    where = f"{key}: " if key else ""
    if error["type"] == "extra_forbidden":
        return where + unknown("key", key.rpartition(".")[2], siblings)
    if error["type"] == "missing":
        return where + "is required"
    if error["type"] == "union_tag_invalid":
        return where + unknown(
            "kind", str(error["ctx"]["tag"]), re.findall(r"'([^']*)'", error["ctx"]["expected_tags"])
        )
    if error["type"] == "value_error":
        return where + str(error["ctx"]["error"])
    # "Input should be a valid integer, unable to parse ..." -> "expected a valid integer"
    expected = error["msg"].replace("Input should be", "expected").split(", unable")[0]
    return f"{where}{expected}, got {error['input']!r}"


def validate(model: Type[M], document: Mapping[str, Any]) -> M:
    """The `model` that `document` describes. Raises `ConfigError` with each key that is wrong."""
    try:
        return model.model_validate(document)
    except ValidationError as e:
        raise ConfigError("; ".join(_message(model, error) for error in e.errors())) from None
