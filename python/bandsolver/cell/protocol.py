"""Cycling protocols.

A protocol string such as ``'cc C=1 Vmin=2.5; rest t=600; cc C=-1 Vmax=4.2; cv V=4.2 Imin=0.05'``
is parsed into a list of Step objects. The model chooses the unit of the currents and the key that sets them:
``C=`` above for C-rates, or ``I=`` for mA/g. Positive currents discharge.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

KINDS = ("cc", "cv", "rest")
_KEYS = {"cc": {"t", "vmin", "vmax"}, "cv": {"v", "t", "imin"}, "rest": {"t"}}      # and cc's current


@dataclass(frozen=True)
class Step:
    kind: str
    rate: float = 0.0               # cc: current in the model's unit (positive = discharge)
    V: float = 0.0                  # cv: held voltage [V]
    t: Optional[float] = None       # maximum duration [s]
    Vmin: float = 0.0
    Vmax: float = 0.0
    Imin: Optional[float] = None    # cv: end when |I| <= Imin (the same unit)


def _number(text: str, n: int) -> float:
    try:
        value = float(text.lower().replace("d", "e"))
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or "_" in text:
        raise ValueError(f"step {n}: bad number {text!r}")
    return value


def parse(text: str, *, key: str, V_min: float, V_max: float, default: Optional[float] = None) -> list[Step]:
    """The steps of a protocol text. `key` names a cc step's current ('C' or 'I'); V_min and V_max are the cutoffs of
    steps that set none. An empty text is one cc step at the current `default`, or an error without one."""
    text = (text or "").strip()
    if not text:
        if default is None:
            raise ValueError("empty protocol")
        return [Step("cc", rate=default, Vmin=V_min, Vmax=V_max)]
    steps = []
    for n, part in enumerate(filter(None, (s.strip() for s in text.split(";"))), start=1):
        words = part.split()
        kind = words[0].lower()
        if kind not in KINDS:
            raise ValueError(f"step {n}: unknown step type {words[0]!r} (expected cc, cv or rest)")
        kv = {}
        for w in words[1:]:
            if "=" not in w:
                raise ValueError(f"step {n}: expected key=value, got {w!r}")
            k, v = w.split("=", 1)
            k = k.lower()
            if k not in _KEYS[kind] and not (kind == "cc" and k == key.lower()):
                raise ValueError(f"step {n}: {kind} does not take {k!r}")
            if k in kv:
                raise ValueError(f"step {n}: {k!r} appears twice")
            kv[k] = _number(v, n)
        t = kv.get("t")
        if t is not None and t <= 0:
            raise ValueError(f"step {n}: t must be positive")
        if kind == "cc":
            if key.lower() not in kv:
                raise ValueError(f"step {n}: cc needs {key}=")
            steps.append(Step("cc", rate=kv[key.lower()], t=t, Vmin=kv.get("vmin", V_min), Vmax=kv.get("vmax", V_max)))
        elif kind == "cv":
            if "v" not in kv:
                raise ValueError(f"step {n}: cv needs V=")
            if t is None and "imin" not in kv:
                raise ValueError(f"step {n}: cv needs t= or Imin= to end")
            steps.append(Step("cv", V=kv["v"], t=t, Imin=kv.get("imin"), Vmin=V_min, Vmax=V_max))
        else:
            if t is None:
                raise ValueError(f"step {n}: rest needs t=")
            steps.append(Step("rest", t=t, Vmin=V_min, Vmax=V_max))
    return steps
