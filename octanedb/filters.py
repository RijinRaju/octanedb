"""
Metadata and document filters for OctaneDB.

Filters can be given in three forms, all compiled to a fast predicate:

1. Mongo/ChromaDB-style dictionaries::

       {"category": "tropical"}
       {"price": {"$gte": 5, "$lt": 10}}
       {"$or": [{"color": "red"}, {"tags": {"$contains": "sale"}}]}
       {"details.origin": {"$in": ["IN", "BR"]}}      # dot paths into nested metadata

2. A readable string expression::

       "category == 'tropical' and (price > 5 or tags contains 'sale')"
       "color in ['red', 'yellow'] and not discontinued == true"

3. Any callable ``fn(metadata) -> bool``.

Unknown operators raise :class:`FilterError` when the filter is compiled, so a
typo never silently returns unfiltered results.
"""

import re
from typing import Any, Callable, Dict, List, Optional, Union

__all__ = [
    "FilterError",
    "compile_filter",
    "compile_document_filter",
    "parse_filter_string",
    "matches",
]

Predicate = Callable[[Dict[str, Any]], bool]
DocPredicate = Callable[[Optional[str]], bool]
FilterSpec = Union[None, str, Dict[str, Any], Callable[[Dict[str, Any]], bool]]

_MISSING = object()


class FilterError(ValueError):
    """Raised when a filter expression is invalid."""


# --------------------------------------------------------------------------- #
# Value helpers
# --------------------------------------------------------------------------- #


def _resolve(metadata: Dict[str, Any], path: str) -> Any:
    """Look up ``path`` in metadata, following dots into nested dicts."""
    if not isinstance(metadata, dict):
        return _MISSING
    if path in metadata:
        return metadata[path]
    if "." not in path:
        return _MISSING
    current: Any = metadata
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return _MISSING
    return current


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _scalar_eq(a: Any, b: Any) -> bool:
    # Keep booleans distinct from 0/1, which Python otherwise treats as equal.
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    return a == b


def _eq(field_value: Any, target: Any) -> bool:
    if field_value is _MISSING:
        return False
    if isinstance(field_value, list) and not isinstance(target, list):
        return any(_scalar_eq(item, target) for item in field_value)
    return _scalar_eq(field_value, target)


def _comparable(a: Any, b: Any) -> bool:
    return (_is_number(a) and _is_number(b)) or (isinstance(a, str) and isinstance(b, str))


def _make_cmp(op: Callable[[Any, Any], bool]) -> Callable[[Any, Any], bool]:
    def compare(field_value: Any, target: Any) -> bool:
        if field_value is _MISSING:
            return False
        if isinstance(field_value, list):
            return any(_comparable(v, target) and op(v, target) for v in field_value)
        return _comparable(field_value, target) and op(field_value, target)

    return compare


_gt = _make_cmp(lambda a, b: a > b)
_gte = _make_cmp(lambda a, b: a >= b)
_lt = _make_cmp(lambda a, b: a < b)
_lte = _make_cmp(lambda a, b: a <= b)


def _in(field_value: Any, targets: Any) -> bool:
    if field_value is _MISSING:
        return False
    if isinstance(field_value, list):
        return any(_scalar_eq(v, t) for v in field_value for t in targets)
    return any(_scalar_eq(field_value, t) for t in targets)


def _contains(field_value: Any, target: Any) -> bool:
    if field_value is _MISSING:
        return False
    if isinstance(field_value, str):
        return isinstance(target, str) and target in field_value
    if isinstance(field_value, list):
        return any(_scalar_eq(v, target) for v in field_value)
    return False


# --------------------------------------------------------------------------- #
# Dictionary compiler
# --------------------------------------------------------------------------- #

_FIELD_OPERATORS = {
    "$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin", "$exists",
    "$regex", "$options", "$contains", "$not_contains", "$size", "$not", "$text",
}
_LOGICAL_OPERATORS = {"$and", "$or", "$nor", "$not"}


def _compile_field(path: str, condition: Any) -> Predicate:
    """Compile the condition attached to one metadata field."""
    if not (isinstance(condition, dict) and condition and all(
        isinstance(k, str) and k.startswith("$") for k in condition
    )):
        # Literal value: implicit equality.
        target = condition
        return lambda md: _eq(_resolve(md, path), target)

    unknown = set(condition) - _FIELD_OPERATORS
    if unknown:
        raise FilterError(f"Unknown operator(s) {sorted(unknown)} for field '{path}'")

    checks: List[Predicate] = []
    for op, target in condition.items():
        if op == "$options":
            continue
        if op == "$eq":
            checks.append(lambda md, t=target: _eq(_resolve(md, path), t))
        elif op == "$ne":
            checks.append(lambda md, t=target: not _eq(_resolve(md, path), t))
        elif op in ("$gt", "$gte", "$lt", "$lte"):
            fn = {"$gt": _gt, "$gte": _gte, "$lt": _lt, "$lte": _lte}[op]
            checks.append(lambda md, t=target, f=fn: f(_resolve(md, path), t))
        elif op in ("$in", "$nin"):
            if not isinstance(target, (list, tuple, set)):
                raise FilterError(f"{op} for field '{path}' needs a list, got {type(target).__name__}")
            values = list(target)
            if op == "$in":
                checks.append(lambda md, v=values: _in(_resolve(md, path), v))
            else:
                checks.append(lambda md, v=values: not _in(_resolve(md, path), v))
        elif op == "$exists":
            want = bool(target)
            checks.append(lambda md, w=want: (_resolve(md, path) is not _MISSING) == w)
        elif op == "$regex":
            flags = re.IGNORECASE if "i" in str(condition.get("$options", "")) else 0
            try:
                pattern = re.compile(str(target), flags)
            except re.error as exc:
                raise FilterError(f"Invalid regex for field '{path}': {exc}") from exc

            def regex_check(md: Dict[str, Any], p: "re.Pattern[str]" = pattern) -> bool:
                value = _resolve(md, path)
                if isinstance(value, list):
                    return any(isinstance(v, str) and p.search(v) for v in value)
                return isinstance(value, str) and p.search(value) is not None

            checks.append(regex_check)
        elif op == "$contains":
            checks.append(lambda md, t=target: _contains(_resolve(md, path), t))
        elif op == "$not_contains":
            checks.append(lambda md, t=target: not _contains(_resolve(md, path), t))
        elif op == "$size":
            checks.append(
                lambda md, t=target: isinstance(_resolve(md, path), list)
                and len(_resolve(md, path)) == t
            )
        elif op == "$text":
            needle = str(target).lower()
            checks.append(
                lambda md, n=needle: isinstance(_resolve(md, path), str)
                and n in _resolve(md, path).lower()
            )
        elif op == "$not":
            inner = _compile_field(path, target)
            checks.append(lambda md, f=inner: not f(md))

    if len(checks) == 1:
        return checks[0]
    return lambda md: all(check(md) for check in checks)


def _compile_dict(spec: Any) -> Predicate:
    if isinstance(spec, list):
        parts = [_compile_dict(item) for item in spec]
        return lambda md: all(p(md) for p in parts)
    if not isinstance(spec, dict):
        raise FilterError(f"Filter must be a dict, string or callable, got {type(spec).__name__}")
    if not spec:
        return lambda md: True

    parts: List[Predicate] = []
    for key, value in spec.items():
        if not isinstance(key, str):
            raise FilterError(f"Filter keys must be strings, got {key!r}")
        if key.startswith("$"):
            if key not in _LOGICAL_OPERATORS:
                raise FilterError(f"Unknown top-level operator '{key}'")
            if key == "$not":
                inner = _compile_dict(value)
                parts.append(lambda md, f=inner: not f(md))
                continue
            if not isinstance(value, list) or not value:
                raise FilterError(f"{key} needs a non-empty list of filters")
            subs = [_compile_dict(item) for item in value]
            if key == "$and":
                parts.append(lambda md, s=subs: all(f(md) for f in s))
            elif key == "$or":
                parts.append(lambda md, s=subs: any(f(md) for f in s))
            else:  # $nor
                parts.append(lambda md, s=subs: not any(f(md) for f in s))
        else:
            parts.append(_compile_field(key, value))

    if len(parts) == 1:
        return parts[0]
    return lambda md: all(p(md) for p in parts)


def compile_filter(spec: FilterSpec) -> Optional[Predicate]:
    """
    Compile a metadata filter into a predicate.

    Returns ``None`` when there is no filter (``None``, ``{}`` or ``""``).
    """
    if spec is None:
        return None
    if callable(spec) and not isinstance(spec, (dict, str)):
        user_fn = spec

        def call_user(md: Dict[str, Any]) -> bool:
            return bool(user_fn(md or {}))

        return call_user
    if isinstance(spec, str):
        if not spec.strip():
            return None
        spec = parse_filter_string(spec)
    if isinstance(spec, dict) and not spec:
        return None
    predicate = _compile_dict(spec)

    def safe(md: Optional[Dict[str, Any]]) -> bool:
        return predicate(md if md is not None else {})

    return safe


def matches(metadata: Dict[str, Any], spec: FilterSpec) -> bool:
    """Return True when ``metadata`` satisfies ``spec``."""
    predicate = compile_filter(spec)
    return True if predicate is None else predicate(metadata)


# --------------------------------------------------------------------------- #
# Document filters (ChromaDB ``where_document``)
# --------------------------------------------------------------------------- #


def compile_document_filter(spec: Any) -> Optional[DocPredicate]:
    """
    Compile a ``where_document`` filter.

    Supports ``{"$contains": "text"}``, ``{"$not_contains": "text"}``,
    ``{"$regex": "pattern"}``, ``{"$and": [...]}``, ``{"$or": [...]}`` and a
    plain string (shorthand for ``$contains``).
    """
    if spec is None or spec == {} or spec == "":
        return None
    if isinstance(spec, str):
        spec = {"$contains": spec}
    if callable(spec) and not isinstance(spec, dict):
        fn = spec
        return lambda doc: bool(fn(doc))
    if not isinstance(spec, dict):
        raise FilterError("where_document must be a dict or string")

    parts: List[DocPredicate] = []
    for op, value in spec.items():
        if op == "$contains":
            needle = str(value)
            parts.append(lambda d, n=needle: d is not None and n in d)
        elif op == "$not_contains":
            needle = str(value)
            parts.append(lambda d, n=needle: d is None or n not in d)
        elif op == "$icontains":
            needle = str(value).lower()
            parts.append(lambda d, n=needle: d is not None and n in d.lower())
        elif op == "$regex":
            try:
                pattern = re.compile(str(value))
            except re.error as exc:
                raise FilterError(f"Invalid where_document regex: {exc}") from exc
            parts.append(lambda d, p=pattern: d is not None and p.search(d) is not None)
        elif op in ("$and", "$or"):
            if not isinstance(value, list) or not value:
                raise FilterError(f"{op} needs a non-empty list")
            subs = [compile_document_filter(item) for item in value]
            subs_ok = [s for s in subs if s is not None]
            if op == "$and":
                parts.append(lambda d, s=subs_ok: all(f(d) for f in s))
            else:
                parts.append(lambda d, s=subs_ok: any(f(d) for f in s))
        else:
            raise FilterError(f"Unknown where_document operator '{op}'")

    if len(parts) == 1:
        return parts[0]
    return lambda d: all(p(d) for p in parts)


# --------------------------------------------------------------------------- #
# String expression parser
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<string>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")
      | (?P<number>-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)
      | (?P<op>==|!=|>=|<=|=|>|<|&&|\|\|)
      | (?P<punct>[()\[\],!])
      | (?P<ident>`[^`]+`|[A-Za-z_][A-Za-z0-9_.\-]*)
    )
    """,
    re.VERBOSE,
)

_KEYWORDS = {"and", "or", "not", "in", "contains", "exists", "matches", "true", "false", "null", "none"}
_OP_MAP = {"==": "$eq", "=": "$eq", "!=": "$ne", ">": "$gt", ">=": "$gte", "<": "$lt", "<=": "$lte"}


def _tokenize(text: str) -> List[tuple]:
    tokens = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if not match or match.end() == pos:
            raise FilterError(f"Cannot parse filter near: {text[pos:pos + 20]!r}")
        pos = match.end()
        kind = match.lastgroup
        value = match.group(kind)
        if kind == "ident":
            if value.startswith("`"):
                tokens.append(("ident", value[1:-1]))
            elif value.lower() in _KEYWORDS:
                tokens.append(("kw", value.lower()))
            else:
                tokens.append(("ident", value))
        elif kind == "op" and value in ("&&", "||"):
            tokens.append(("kw", "and" if value == "&&" else "or"))
        elif kind == "punct" and value == "!":
            tokens.append(("kw", "not"))
        else:
            tokens.append((kind, value))
    return tokens


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.tokens = _tokenize(text)
        self.pos = 0

    def peek(self, offset: int = 0) -> Optional[tuple]:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else None

    def take(self) -> tuple:
        token = self.peek()
        if token is None:
            raise FilterError(f"Unexpected end of filter: {self.text!r}")
        self.pos += 1
        return token

    def expect(self, kind: str, value: Optional[str] = None) -> tuple:
        token = self.take()
        if token[0] != kind or (value is not None and token[1] != value):
            raise FilterError(f"Expected {value or kind} but found {token[1]!r} in {self.text!r}")
        return token

    def is_kw(self, word: str, offset: int = 0) -> bool:
        token = self.peek(offset)
        return token is not None and token[0] == "kw" and token[1] == word

    def parse(self) -> Dict[str, Any]:
        result = self.parse_or()
        if self.peek() is not None:
            raise FilterError(f"Unexpected {self.peek()[1]!r} in filter {self.text!r}")
        return result

    def parse_or(self) -> Dict[str, Any]:
        parts = [self.parse_and()]
        while self.is_kw("or"):
            self.take()
            parts.append(self.parse_and())
        return parts[0] if len(parts) == 1 else {"$or": parts}

    def parse_and(self) -> Dict[str, Any]:
        parts = [self.parse_not()]
        while self.is_kw("and"):
            self.take()
            parts.append(self.parse_not())
        return parts[0] if len(parts) == 1 else {"$and": parts}

    def parse_not(self) -> Dict[str, Any]:
        if self.is_kw("not"):
            self.take()
            return {"$not": self.parse_not()}
        return self.parse_primary()

    def parse_primary(self) -> Dict[str, Any]:
        token = self.peek()
        if token == ("punct", "("):
            self.take()
            inner = self.parse_or()
            self.expect("punct", ")")
            return inner
        field_token = self.take()
        if field_token[0] not in ("ident", "string"):
            raise FilterError(f"Expected a field name but found {field_token[1]!r}")
        field = field_token[1] if field_token[0] == "ident" else self._unquote(field_token[1])
        return self.parse_condition(field)

    def parse_condition(self, field: str) -> Dict[str, Any]:
        negate = False
        if self.is_kw("not"):
            self.take()
            negate = True
        token = self.take()
        if token[0] == "op" and not negate:
            return {field: {_OP_MAP[token[1]]: self.parse_value()}}
        if token[0] == "kw" and token[1] == "in":
            values = self.parse_value()
            if not isinstance(values, list):
                raise FilterError(f"'in' needs a list, e.g. {field} in ['a', 'b']")
            return {field: {"$nin" if negate else "$in": values}}
        if token[0] == "kw" and token[1] == "contains":
            value = self.parse_value()
            return {field: {"$not_contains" if negate else "$contains": value}}
        if token[0] == "kw" and token[1] == "exists":
            return {field: {"$exists": not negate}}
        if token[0] == "kw" and token[1] == "matches":
            value = self.parse_value()
            condition = {field: {"$regex": value}}
            return {"$not": condition} if negate else condition
        raise FilterError(f"Unexpected {token[1]!r} after field '{field}' in {self.text!r}")

    @staticmethod
    def _unquote(raw: str) -> str:
        body = raw[1:-1]
        return re.sub(r"\\(.)", r"\1", body)

    def parse_value(self) -> Any:
        token = self.take()
        kind, raw = token
        if kind == "string":
            return self._unquote(raw)
        if kind == "number":
            return float(raw) if any(c in raw for c in ".eE") else int(raw)
        if kind == "kw" and raw in ("true", "false"):
            return raw == "true"
        if kind == "kw" and raw in ("null", "none"):
            return None
        if token == ("punct", "["):
            values = []
            if self.peek() == ("punct", "]"):
                self.take()
                return values
            while True:
                values.append(self.parse_value())
                sep = self.take()
                if sep == ("punct", "]"):
                    return values
                if sep != ("punct", ","):
                    raise FilterError(f"Expected ',' or ']' in list, found {sep[1]!r}")
        if kind == "ident":
            # Bare words are accepted as strings: category == tropical
            return raw
        raise FilterError(f"Expected a value but found {raw!r}")


def parse_filter_string(text: str) -> Dict[str, Any]:
    """Parse a string filter expression into the dictionary form."""
    return _Parser(text).parse()
