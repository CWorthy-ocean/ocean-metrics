"""Limits as data: when a check's finding is a pass, a report or a stop, and why.

Every number a check judges is judged against a limit read from YAML, never one written
into the code. The package ships its defaults in ``limits.yaml`` beside this module; a
suite's ``limits: <file>`` names a site profile whose entries replace the defaults of
the same name (:func:`load`). A limits file has three sections, each a mapping of names
to a :class:`Limit`:

``ranges``
    Per variable of model output (:func:`ocean_metrics.health`) and input files
    (:func:`ocean_metrics.input_health`): the values one ocean cell may hold. ``pH`` is
    every pH variable (``MARBL_PH_3D``, ``PH_ALT_CO2``, ...), and ``*`` every variable
    with no entry of its own, a concentration. A boundary file's side suffix
    (``temp_south``) is dropped before the lookup.
``rivers``
    Per tracer of the river forcing (:func:`ocean_metrics.rivers`): the values river
    water may carry. ``*`` is any other tracer.
``checks``
    Per check ``id`` (``health.nonfinite``, ``halifax.cfl_hotspots``): the number a
    check's record carries -- a count, a share, a ratio, a project's own measure.

A :class:`Limit` gives ``info``, ``report`` and ``stop`` rules (:class:`Rule`), each one
rule or a list, and the ``basis`` of its numbers. A rule names the values that are
outside it (``below``, ``above``). In ``ranges`` it is applied to every ocean cell, and
the rule applies when more than ``share_pct`` percent of the cells it counts are outside
at some step; ``where`` narrows the cells it counts by the depth of the bottom
(:class:`Where`). Halifax's "T below -2 C stops, except in cells shallower than 20 m"::

    ranges:
      temp:
        report: {below: -2.0, above: 25.0}
        stop:
          - {below: -2.0, where: {bottom_deeper_than: 20}}
          - {below: -3.0}
          - {above: 25.0}
        basis: "D41: shelf water near freezing; shallow cells may dip below -2 C."

The level of a finding is the most severe whose rules any value breaks: ``stop`` over
``report`` over ``info``, else ``pass``. See "Limits" in ``docs/guide/checks.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

__all__ = [
    "DEFAULT_FILE",
    "SECTIONS",
    "Limit",
    "Limits",
    "Rule",
    "Where",
    "load",
]

#: The limits the package ships: every number the built-in checks judge by.
DEFAULT_FILE = Path(__file__).with_name("limits.yaml")

#: The sections of a limits file, in order.
SECTIONS = ("ranges", "rivers", "checks")

#: The levels a :class:`Limit`'s rules give, least severe first.
_RULE_LEVELS = ("info", "report", "stop")

#: The side a boundary file's variable names end with (``temp_south``).
_SIDE_SUFFIX = re.compile(r"_(south|north|east|west)$")


def _is_ph(name: str) -> bool:
    """Return whether ``name`` is a pH variable (``pH``, ``MARBL_PH_3D``, ...)."""
    return "_PH_" in name or name.upper().split("_")[0] == "PH"


class Where(BaseModel):
    """Which cells a range rule counts, by the depth of the bottom (``h``, in m).

    ``bottom_deeper_than: 20`` counts only cells over water deeper than 20 m;
    ``bottom_shallower_than`` only cells over water shallower than that. Both may be
    given (a band of depths).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    bottom_deeper_than: float | None = None
    bottom_shallower_than: float | None = None

    @model_validator(mode="after")
    def _says_something(self) -> Where:
        if self.bottom_deeper_than is None and self.bottom_shallower_than is None:
            raise ValueError(
                "where: needs bottom_deeper_than or bottom_shallower_than (m)"
            )
        return self

    def mask(self, h: Any) -> Any:
        """Return which cells count, for the bottom depth ``h`` (an array)."""
        keep = h == h  # True wherever h is a number
        if self.bottom_deeper_than is not None:
            keep = keep & (h > self.bottom_deeper_than)
        if self.bottom_shallower_than is not None:
            keep = keep & (h < self.bottom_shallower_than)
        return keep

    def text(self) -> str:
        parts = []
        if self.bottom_deeper_than is not None:
            parts.append(f"deeper than {self.bottom_deeper_than:g} m")
        if self.bottom_shallower_than is not None:
            parts.append(f"shallower than {self.bottom_shallower_than:g} m")
        return "where the bottom is " + " and ".join(parts)


class Rule(BaseModel):
    """Values outside a rule: below ``below`` or above ``above`` (either may be absent).

    For a cell-wise range, ``share_pct`` is how much of the counted cells (percent)
    may be outside at a step before the rule applies, and ``where`` which cells are
    counted. A rule of a ``checks`` or ``rivers`` entry judges one number and takes
    neither.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    below: float | None = None
    above: float | None = None
    share_pct: float = Field(default=0.0, ge=0.0)
    where: Where | None = None

    @model_validator(mode="after")
    def _bounded(self) -> Rule:
        if self.below is None and self.above is None:
            raise ValueError("a rule needs below: or above: (or both)")
        if self.below is not None and self.above is not None:
            if self.below > self.above:
                raise ValueError(
                    f"a rule's below: ({self.below:g}) is above its above: "
                    f"({self.above:g})"
                )
        return self

    def bounds(self) -> tuple[float, float]:
        """Return ``(below, above)``, ``-inf``/``inf`` for a side with no bound."""
        return (
            -math.inf if self.below is None else self.below,
            math.inf if self.above is None else self.above,
        )

    def outside(self, x: Any) -> Any:
        """Return whether ``x`` (a number or an array) breaks the rule; NaN never does."""
        out = False
        if self.below is not None:
            out = out | (x < self.below)
        if self.above is not None:
            out = out | (x > self.above)
        return out

    def text(self) -> str:
        """Return the rule in words: ``below -2``, ``outside -2.5 to 36``, ..."""
        if self.below is not None and self.above is not None:
            text = f"outside {self.below:g} to {self.above:g}"
        elif self.below is not None:
            text = f"below {self.below:g}"
        else:
            text = f"above {self.above:g}"
        if self.where is not None:
            text += f" {self.where.text()}"
        if self.share_pct:
            text += f" in more than {self.share_pct:g}% of cells"
        return text


def _rules(value: Any) -> Any:
    """Let a level be written as one rule (a mapping) as well as a list of them."""
    return [value] if isinstance(value, dict) else value


class Limit(BaseModel):
    """The rules of one name (a variable, a tracer, a check) and the basis for them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    info: list[Rule] = Field(default_factory=list)
    report: list[Rule] = Field(default_factory=list)
    stop: list[Rule] = Field(default_factory=list)
    basis: str = Field(min_length=1)

    _one_or_many = field_validator("info", "report", "stop", mode="before")(
        lambda cls, v: _rules(v)
    )

    @model_validator(mode="after")
    def _has_a_rule(self) -> Limit:
        if not (self.info or self.report or self.stop):
            raise ValueError("a limit needs at least one info:, report: or stop: rule")
        return self

    def rules(self) -> list[tuple[str, Rule]]:
        """Return ``(level, rule)`` for every rule, least severe level first."""
        return [(level, r) for level in _RULE_LEVELS for r in getattr(self, level)]

    def report_bounds(self) -> tuple[float, float]:
        """Return the first report rule's :meth:`Rule.bounds`; ``(-inf, inf)`` if none.

        The plausible range a table or figure shows for a variable.
        """
        return self.report[0].bounds() if self.report else (-math.inf, math.inf)

    def level(self, value: float) -> str:
        """Return the level of one number: the most severe level whose rule it breaks.

        An infinite value breaks every rule on its side; NaN breaks none (a caller
        that has NaN cannot judge, and says so).
        """
        for level in reversed(_RULE_LEVELS):
            if any(bool(r.outside(value)) for r in getattr(self, level)):
                return level
        return "pass"

    def text(self) -> str:
        """Return the rules in words, by level: ``report below 0; stop above 3``."""
        return "; ".join(
            f"{level} {' or '.join(r.text() for r in getattr(self, level))}"
            for level in _RULE_LEVELS
            if getattr(self, level)
        )


class Limits(BaseModel):
    """A whole limits file: ``ranges``, ``rivers`` and ``checks`` (see the module).

    Build one with :func:`load`. It remembers where each entry came from (the shipped
    defaults or a site file) and the files' hashes, for the records and the manifest.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    ranges: dict[str, Limit] = Field(default_factory=dict)
    rivers: dict[str, Limit] = Field(default_factory=dict)
    checks: dict[str, Limit] = Field(default_factory=dict)

    #: ``{(section, name): "default" or the site file's path}``
    _origin: dict[tuple[str, str], str] = PrivateAttr(default_factory=dict)
    #: what :meth:`info` reports
    _files: dict[str, Any] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _one_number_per_rule(self) -> Limits:
        for section in ("rivers", "checks"):
            for name, limit in getattr(self, section).items():
                for level, rule in limit.rules():
                    if rule.where is not None or rule.share_pct:
                        raise ValueError(
                            f"{section}: {name}: {level}: where: and share_pct: are "
                            "for cell-wise ranges (the ranges: section); a "
                            f"{section}: rule judges one number"
                        )
        return self

    # -- looking a name up

    def range_for(self, variable: str) -> tuple[str, Limit]:
        """Return ``(entry name, Limit)`` of a variable's cell-wise range.

        Its own entry (after dropping a boundary side suffix), else ``pH`` for a pH
        variable, else ``*``.
        """
        base = _SIDE_SUFFIX.sub("", variable)
        for name in (base, "pH" if _is_ph(base) else None, "*"):
            if name is not None and name in self.ranges:
                return name, self.ranges[name]
        raise KeyError(f"limits: ranges: has no entry for {variable!r} and no '*'")

    def river_for(self, tracer: str) -> tuple[str, Limit]:
        """Return ``(entry name, Limit)`` of a river tracer: its own entry, else ``*``."""
        for name in (tracer, "*"):
            if name in self.rivers:
                return name, self.rivers[name]
        raise KeyError(f"limits: rivers: has no entry for {tracer!r} and no '*'")

    def check_for(self, id: str) -> Limit | None:
        """Return the ``checks`` entry of a check ``id``, or ``None``."""
        return self.checks.get(id)

    # -- what judged a record

    def describe(self, section: str, name: str) -> dict[str, Any]:
        """Return a limit as a check record carries it: rules, basis and origin."""
        limit = getattr(self, section)[name]
        return {
            "section": section,
            "name": name,
            **limit.model_dump(mode="json", exclude_defaults=True),
            "from": self._origin.get((section, name), "default"),
        }

    def fingerprint(self, section: str, names: list[str]) -> str:
        """Return a hash of the entries ``names`` resolve to, for a cache key.

        A scan's counts depend on the rules it counted against; a change to any of them
        must miss the cache.
        """
        look = {"ranges": self.range_for, "rivers": self.river_for}[section]
        payload = {}
        for name in sorted(set(names)):
            key, limit = look(name)
            payload[name] = [key, limit.model_dump(mode="json")]
        text = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def info(self) -> dict[str, Any]:
        """Return which files these limits came from, with their sha256 hashes."""
        return dict(self._files)

    def to_yaml(self) -> str:
        """Return the limits in force as YAML, each entry with its origin noted."""
        import yaml

        data = self.model_dump(mode="json", exclude_defaults=True)
        head = "# The limits that judged this run: the shipped defaults"
        if self._files.get("file"):
            head += f", with the entries of {self._files['file']}"
        return head + ".\n" + yaml.safe_dump(data, sort_keys=False)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> Limits:
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"limits: {path} must be a mapping of {list(SECTIONS)}")
    try:
        return Limits.model_validate(raw)
    except ValueError as exc:
        raise ValueError(f"limits: {path}: {exc}") from exc


def load(path: str | Path | None = None) -> Limits:
    """Return the limits in force: the shipped defaults, with ``path``'s entries over them.

    A site file's entry replaces the default of the same section and name whole (its
    rules and basis); everything it does not name keeps the default. ``None`` is the
    defaults alone. A file that does not parse or validate raises :class:`ValueError`
    naming it.
    """
    default = _read(DEFAULT_FILE)
    files: dict[str, Any] = {
        "file": None,
        "sha256": None,
        "default_sha256": _sha256(DEFAULT_FILE),
    }
    if path is None:
        default._files = files
        return default
    path = Path(path).expanduser().resolve()
    site = _read(path)
    merged = {s: {**getattr(default, s), **getattr(site, s)} for s in SECTIONS}
    out = Limits.model_validate(
        {s: {k: v.model_dump() for k, v in m.items()} for s, m in merged.items()}
    )
    out._origin = {(s, name): str(path) for s in SECTIONS for name in getattr(site, s)}
    out._files = {**files, "file": str(path), "sha256": _sha256(path)}
    return out
