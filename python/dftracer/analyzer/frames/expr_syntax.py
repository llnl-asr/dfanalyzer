"""Parse the pandas-syntax strings that `expr.py` evaluates. Needs no frame library, so checking one is cheap."""

from __future__ import annotations

import ast
import io
import tokenize

_BOOL_TOKENS = {"&": "and", "|": "or", "~": "not"}
# `@name` parses as this prefix plus the name, the prefix pandas eval uses, so a local never shadows a column.
LOCAL_PREFIX = "__pd_eval_local_"


def expression_names(expr: str) -> set[str]:
    """The column names a pandas `eval` expression reads; `@name` locals and an assignment target are left out."""
    _, body = parse_expression(expr)
    return {n.id for n in ast.walk(body) if isinstance(n, ast.Name) and not n.id.startswith(LOCAL_PREFIX)}


def _pandas_source(expr: str) -> str:
    """`expr` as Python source with pandas precedence: `&`, `|` and `~` bind looser than comparisons."""
    tokens = []
    local = False
    for tok in tokenize.generate_tokens(io.StringIO(expr.strip()).readline):
        if tok.type == tokenize.OP and tok.string in _BOOL_TOKENS:
            tok = tok._replace(type=tokenize.NAME, string=_BOOL_TOKENS[tok.string])
        elif tok.type == tokenize.OP and tok.string == "@":
            local = True
            continue
        elif local and tok.type == tokenize.NAME:
            tok = tok._replace(string=LOCAL_PREFIX + tok.string)
        local = False
        tokens.append((tok.type, tok.string))
    return tokenize.untokenize(tokens).strip()


def check_expression(expr: str) -> None:
    """Raise a SyntaxError or ValueError when `expr` cannot be parsed."""
    parse_expression(expr)


def parse_expression(expr: str) -> tuple[str | None, ast.expr]:
    """The assignment target of `expr` (None without one) and the tree of its value."""
    tree = ast.parse(_pandas_source(expr), mode="exec")
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assign):
        node = tree.body[0]
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            return node.targets[0].id, node.value
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        return None, tree.body[0].value
    raise ValueError(f"not a pandas eval expression: {expr!r}")
