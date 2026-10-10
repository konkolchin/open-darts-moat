"""Objectives of ``optimize`` studies, computed from one member's observation and realization.

An objective is ``f(observed, realization, **params) -> {"value": float, ...}``: ``observed`` is the
member's ``{"time": [...], "values": {"<well>:<quantity>": [...]}}``, ``realization`` the member's
realization dict and ``params`` the other keys of ``design.objective``. The extra keys of the result
are reported per candidate (scenario means). Two objectives work with every adapter; an adapter adds
its own through ``ModelAdapter.objectives`` (the doublet: ``heat_npv``).

- ``final``: ``terms`` {"<well>:<quantity>": weight}, the weighted sum of the values at the last
  report time (cumulative masses, in-place quantities).
- ``cumulative``: ``terms`` {"<well>:<quantity>": weight}, the weighted sum of the time integrals of
  rates (trapezoids over the report times, the first rate held from time zero). Weights carry the
  sign of the rates as the adapter reports them: open-DARTS well rates (the Brugge proxy) are
  negative for producers, Eclipse-style vectors (the testbench Egg WOPR) positive.

An adapter objective may list the observed quantities it reads in ``requires``; ``estimate``
checks them, like the ``terms``, against the observations.
"""

from __future__ import annotations

import numpy as np


def _series(observed: dict, key: str) -> np.ndarray:
    try:
        return np.asarray(observed["values"][key], dtype=float)
    except KeyError:
        known = ", ".join(sorted(observed["values"]))
        raise KeyError(
            f"objective term {key!r} is not observed; observed: {known}"
        ) from None


def integral(times, values) -> float:
    """Trapezoid of ``values`` over ``times`` from time zero, the first value held from zero."""
    t = np.concatenate([[0.0], np.asarray(times, dtype=float)])
    v = np.asarray(values, dtype=float)
    return float(np.trapezoid(np.concatenate([v[:1], v]), t))


def final(observed: dict, realization: dict, terms: dict) -> dict:
    parts = {key: float(_series(observed, key)[-1]) for key in terms}
    return {"value": sum(w * parts[key] for key, w in terms.items()), **parts}


def cumulative(observed: dict, realization: dict, terms: dict) -> dict:
    times = observed["time"]
    parts = {key: integral(times, _series(observed, key)) for key in terms}
    return {"value": sum(w * parts[key] for key, w in terms.items()), **parts}


GENERIC = {"final": final, "cumulative": cumulative}
