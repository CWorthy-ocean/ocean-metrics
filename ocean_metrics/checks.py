r"""Check records and the verdict: what every check found, in one shape.

A check -- the run-health scan (:func:`ocean_metrics.health`), the input-file scan
(:func:`ocean_metrics.input_health`), the river-forcing scan
(:func:`ocean_metrics.rivers`), or a project's own function -- reports what it found as
:class:`CheckRecord`\ s: one per thing it judged, each with a ``level``.

* ``pass``: checked, and within its limit.
* ``info``: worth knowing, not wrong.
* ``report``: outside the report limit: a person should look.
* ``stop``: outside the stop limit: a run that gates on its checks should not go on.
* ``unevaluated``: the check could not say (a value that is NaN, a check that failed).
  It is never a pass, and it never stops a run by itself.

A suite run collects every record into ``checks.json`` beside its report and gives the
**verdict**, the worst level of all its records, in the order of
:data:`VERDICT_ORDER`: could-not-evaluate ranks above ``report`` and below ``stop``.
The verdict is separate from the run's exit code, which says whether the pages drew.
See "Checks and the verdict" in ``docs/guide/suites.md``.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "BUILTIN_LEVELS",
    "LEVELS",
    "UNEVALUATED",
    "VERDICT_ORDER",
    "CheckRecord",
    "builtin",
    "describe",
    "judge",
    "verdict",
    "write",
]

#: The levels a judged record can have, from least to most severe.
LEVELS = ("pass", "info", "report", "stop")

#: The level of a record whose number could not be had or judged.
UNEVALUATED = "unevaluated"

#: How a verdict ranks the levels, least severe first. Could-not-evaluate is above
#: ``report``, so a check that said nothing never reads as a pass, and below ``stop``,
#: so it never stops a run by itself.
VERDICT_ORDER = ("pass", "info", "report", UNEVALUATED, "stop")

Level = Literal["pass", "info", "report", "unevaluated", "stop"]

#: The level each built-in check gives what it finds, and the reason for it, by record
#: ``id``. A check that finds nothing gives ``pass``.
BUILTIN_LEVELS: dict[str, tuple[str, str]] = {
    "health.nonfinite": (
        "stop",
        "NaN or Inf in an ocean cell of model output means the run has blown up.",
    ),
    "health.range": (
        "report",
        "More than 0.1% of ocean cells outside the variable's physical bounds (below "
        "zero for a concentration) at some step.",
    ),
    "health.copy": (
        "report",
        "A variable identical to another one everywhere: ALK_ALT_CO2 equal to ALK "
        "means the CDR perturbation never entered.",
    ),
    "health.all_zero": ("report", "A variable that is zero in every ocean cell."),
    "health.step": (
        "report",
        "A change between adjacent restarts at least 20 times the series' median rate "
        "and over 0.1% of its value.",
    ),
    "health.repeat": (
        "report",
        "A restart identical to the previous one: the same file written twice, or a "
        "field the model no longer updates.",
    ),
    "inputs.nonfinite": (
        "stop",
        "NaN or Inf in an ocean cell of an input file reaches the model.",
    ),
    "inputs.range": (
        "report",
        "More than 0.1% of ocean cells outside the variable's plausible range (below "
        "zero for a concentration or a flux) at some step.",
    ),
    "inputs.copy": ("report", "A variable identical to another one of the file."),
    "inputs.all_zero": ("report", "A variable that is zero in every ocean cell."),
    "inputs.constant": (
        "info",
        "One value at every ocean cell and step: fine for a fixed forcing such as "
        "atmospheric CO2, a mistake for most fields.",
    ),
    "inputs.repeat": (
        "report",
        "A step identical to the previous one: a forcing field that stopped changing.",
    ),
    "rivers.nonfinite": (
        "stop",
        "A missing (NaN) river discharge or concentration reaches the model.",
    ),
    "rivers.discharge": ("report", "A negative river discharge."),
    "rivers.placement": (
        "report",
        "Rivers with discharge but no grid cell of their own in river_index: their "
        "water may enter elsewhere or not at all.",
    ),
    "rivers.range": (
        "report",
        "A river concentration outside the tracer's plausible range for river water.",
    ),
    "rivers.identical": ("report", "A river tracer equal to another in every river."),
}


class CheckRecord(BaseModel):
    """One thing a check judged: what, where, when, its number and its level.

    Attributes
    ----------
    id
        The check that made it, dotted: ``health.range``, ``inputs.nonfinite``, or a
        project's own (``halifax.cfl_hotspots``).
    source
        What it read: a catalog source name, or a file or folder.
    quantity
        The variable or derived quantity judged (``temp``, ``KE``, ``river_volume``),
        ``(all)`` for the whole source.
    value
        The number judged, in the check's own terms (a percentage of cells, a count, a
        maximum); ``None`` when the check has no number. A value that is NaN or
        infinite makes the record ``unevaluated``: it cannot be judged.
    where
        Where the finding is, as plain values (``{"time": ..., "lon": ..., "lat":
        ..., "depth": ...}``); empty for the whole domain.
    when
        The window the check covered, an ISO time or ``start/end``; ``None`` for a
        source with no time axis.
    limit
        The limit that judged it, with its basis.
    level
        One of :data:`LEVELS`, or ``unevaluated``. ``None`` from a check that leaves
        the level to its limit; :func:`judge` sets it.
    message
        What was found, in plain words.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    source: str
    quantity: str
    value: float | None = None
    where: dict[str, Any] = Field(default_factory=dict)
    when: str | None = None
    limit: dict[str, Any] | None = None
    level: Level | None = None
    message: str

    @model_validator(mode="before")
    @classmethod
    def _non_finite_cannot_be_judged(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if isinstance(data.get("where"), dict):
            plain = {k: _plain(v) for k, v in data["where"].items()}
            data = {**data, "where": {k: v for k, v in plain.items() if v is not None}}
        value = data.get("value")
        if (
            isinstance(value, numbers.Real)
            and not isinstance(value, bool)
            and not math.isfinite(float(value))
        ):
            data = {
                **data,
                "value": None,
                "level": UNEVALUATED,
                "message": f"{data.get('message', '')} (its value is {float(value)}, "
                "so it could not be judged)".lstrip(),
            }
        return data


def _plain(value: Any) -> Any:
    """Return ``value`` as a plain JSON value: a time as ISO text, NaN as ``None``."""
    if hasattr(value, "isoformat"):  # datetime, pandas Timestamp
        return None if value != value else value.isoformat()  # NaT != NaT
    if hasattr(value, "item") and not isinstance(value, (list, dict, str)):
        value = value.item()  # a numpy scalar
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def builtin(
    id: str,
    *,
    found: bool,
    source: str,
    quantity: str,
    message: str,
    value: float | None = None,
    where: dict[str, Any] | None = None,
    when: str | None = None,
) -> CheckRecord:
    """Return a built-in check's record: its :data:`BUILTIN_LEVELS` level, or ``pass``.

    ``found`` is whether the check found what it looks for; the limit names the level
    and its basis either way.
    """
    level, basis = BUILTIN_LEVELS[id]
    return CheckRecord(
        id=id,
        source=source,
        quantity=quantity,
        value=value,
        where=where or {},
        when=when,
        limit={"level": level, "basis": basis},
        level=level if found else "pass",
        message=message,
    )


def judge(record: CheckRecord) -> CheckRecord:
    """Return ``record`` with a level: its own, or ``unevaluated`` if it has none.

    A record that leaves its level to a limit, with no limit to give one, cannot be
    judged, and could-not-evaluate is never a pass.
    """
    if record.level is not None:
        return record
    return record.model_copy(
        update={
            "level": UNEVALUATED,
            "message": f"{record.message} (no level, and no limit for {record.id!r})",
        }
    )


def verdict(records: Iterable[CheckRecord]) -> str:
    """Return the worst level of ``records`` (:data:`VERDICT_ORDER`).

    No records at all is ``unevaluated``: nothing was judged. A record still without a
    level counts as ``unevaluated`` too.
    """
    rank = [VERDICT_ORDER.index(r.level or UNEVALUATED) for r in records]
    return VERDICT_ORDER[max(rank)] if rank else UNEVALUATED


def describe(record: CheckRecord) -> str:
    """Return one line for a log: level, check, quantity, source, message."""
    level = (record.level or UNEVALUATED).upper()
    return f"{level} {record.id} {record.quantity} ({record.source}): {record.message}"


def write(
    path: Path,
    records: Iterable[CheckRecord],
    *,
    verdict: str | None,
    limits: dict[str, Any] | None,
    modes: dict[str, Any] | None = None,
    complete: bool = True,
) -> None:
    """Write ``checks.json``: the verdict, the count per level, and every record.

    Records are listed worst first, in the order they were made within a level.
    ``limits`` names the limits that judged them; ``modes`` the run's test modes
    (``smoke``, ``only``, ...), so a test-mode verdict is never read as a real one.
    ``complete=False`` marks a file written before the run finished: a run that dies
    leaves that, not the last run's verdict.
    """
    records = list(records)
    order = sorted(
        range(len(records)),
        key=lambda i: -VERDICT_ORDER.index(records[i].level or UNEVALUATED),
    )
    counts = dict.fromkeys(VERDICT_ORDER, 0)
    for r in records:
        counts[r.level or UNEVALUATED] += 1
    payload = {
        "complete": complete,
        "verdict": verdict,
        "counts": counts,
        "limits": limits,
        "modes": modes,
        "checks": [records[i].model_dump(mode="json") for i in order],
    }
    text = json.dumps(payload, indent=2, allow_nan=False, default=str)
    path.write_text(text, encoding="utf-8")
