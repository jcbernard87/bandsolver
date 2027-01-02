"""Reader for input files: a subset of Fortran's namelist format, so a Fortran program can read the same file.

Supported syntax:

    ! comment
    &group
      name = 1.0d-3, other = 22   ! comments after values
      mode = 'faithful'
    /

Values are integers, reals (e/E/d/D exponents), quoted strings, or .true./.false.
Names are case-insensitive. Arrays and repeat counts are not supported. Anything else in the file is an error.
"""
from __future__ import annotations

import math
import re
from numbers import Integral, Real

_GROUP = re.compile(r"""\s*&(\w*)((?:'[^']*'|"[^"]*"|[^&/'"])*)(/?)""")   # a '/' inside quotes is text
_ENTRY = re.compile(r"""[\s,]*(\w+)\s*=\s*('[^']*'|"[^"]*"|[^\s,='"]+)(?=[\s,]|$)""")


def _strip_comments(text: str) -> str:
    out, quote, comment = [], None, False
    for ch in text:
        if comment:
            comment = ch != "\n"
        elif quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "!":
            comment = True
        if not comment:
            out.append(ch)
    return "".join(out)


def _value(raw: str):
    if raw[0] in "'\"":
        return raw[1:-1]
    low = raw.lower()
    if low in (".true.", "t", ".t."):
        return True
    if low in (".false.", "f", ".f."):
        return False
    if "_" in raw:                       # Python's 1_000 is no Fortran number
        raise ValueError
    try:
        return int(raw)
    except ValueError:
        return float(low.replace("d", "e"))


def parse(text: str) -> dict:
    """Parse namelist text into {group: {name: value}} with lower-case keys. Anything but closed groups of
    `name = value` entries is an error."""
    body = _strip_comments(text)
    out: dict = {}
    pos = 0
    while m := _GROUP.match(body, pos):
        pos = m.end()
        group, content = m.group(1).lower(), m.group(2)
        if group in out:
            raise ValueError(f"namelist group &{group} appears twice")
        if not m.group(3):
            raise ValueError(f"namelist group &{group} has no closing /")
        entries, last, at = {}, f"&{group}", 0
        while e := _ENTRY.match(content, at):
            at = e.end()
            last = e.group(1).lower()
            if last in entries:
                raise ValueError(f"'{last}' appears twice in &{group}")
            try:
                entries[last] = _value(e.group(2))
            except ValueError:
                raise ValueError(f"'{last}' in &{group}: cannot read {e.group(2)}") from None
        if rest := content[at:].strip(" ,\t\r\n"):
            raise ValueError(f"&{group}: expected name = value after {last}, got {rest.splitlines()[0]!r}")
        out[group] = entries
    if rest := body[pos:].strip():
        raise ValueError(f"text outside a namelist group: {rest.splitlines()[0]!r}")
    return out


def typed(val, kind, name: str):
    """val as a setting of type kind. Another type is an error: int() would cut 50.7, and bool('false') is True."""
    kind = getattr(kind, "__name__", kind)
    number = isinstance(val, Real) and not isinstance(val, bool)
    ok, what, convert = {
        "int": (number and isinstance(val, Integral), "an integer", int),
        "str": (isinstance(val, str), "a quoted string", str),
        "bool": (isinstance(val, bool), ".true. or .false.", bool),
    }.get(kind, (number and math.isfinite(val), "a finite number", float))
    if not ok:
        raise ValueError(f"'{name}' must be {what}, got {val!r}")
    return convert(val)


def settings(data: dict, groups: dict, types: dict, extra=("file",)) -> tuple:
    """The parsed file as ({name: value}, {extra name: text}). `groups` lists the names each group takes, `types` gives
    each setting's type ({name: type}), and `extra` names the text settings that are not model parameters."""
    known = {g: {n.lower(): n for n in names} for g, names in groups.items()}
    found = {}
    for group, entries in data.items():
        if group not in known:
            raise ValueError(f"unknown namelist group &{group}")
        for key, val in entries.items():
            if key not in known[group]:
                raise ValueError(f"unknown name {key!r} in &{group}")
            found[known[group][key]] = val
    return ({n: typed(v, types[n], n) for n, v in found.items() if n not in extra},
            {n: typed(v, str, n) for n, v in found.items() if n in extra})
