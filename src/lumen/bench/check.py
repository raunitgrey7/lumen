"""Threshold gate over ``benchmarks/results.json``.

Each rule names a dotted path into the results, a comparison and a value,
so the gate is reviewable in a diff and CI fails loudly when a detector
regresses. A metric that is missing fails the gate instead of passing
silently. Values sit below the measured numbers with margins for
cross-platform floating point and threading differences; the reasoning for
each is in docs/EVALUATION.md.
"""

from __future__ import annotations

import json
import operator
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OPS: dict[str, Callable[[float, float], bool]] = {">=": operator.ge, "<=": operator.le}


@dataclass(frozen=True)
class Rule:
    path: str
    op: str
    value: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Rule:
        if raw["op"] not in OPS:
            raise ValueError(f"unsupported comparison {raw['op']!r}")
        return cls(str(raw["path"]), str(raw["op"]), float(raw["value"]))


@dataclass(frozen=True)
class Outcome:
    rule: Rule
    actual: float | None
    passed: bool

    def line(self) -> str:
        shown = "missing" if self.actual is None else f"{self.actual:.6g}"
        return (
            f"{'PASS' if self.passed else 'FAIL'} {self.rule.path} = {shown} (want {self.rule.op} {self.rule.value:g})"
        )


def lookup(results: dict[str, Any], path: str) -> float | None:
    node: Any = results
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return float(node) if isinstance(node, int | float) and not isinstance(node, bool) else None


def evaluate(results: dict[str, Any], rules: list[Rule]) -> list[Outcome]:
    outcomes = []
    for rule in rules:
        actual = lookup(results, rule.path)
        outcomes.append(Outcome(rule, actual, actual is not None and OPS[rule.op](actual, rule.value)))
    return outcomes


def load_rules(path: Path) -> list[Rule]:
    return [Rule.from_dict(raw) for raw in json.loads(path.read_text())["rules"]]


def check(results_path: Path, thresholds_path: Path) -> bool:
    """Print one line per rule; True when every rule passes."""
    outcomes = evaluate(json.loads(results_path.read_text()), load_rules(thresholds_path))
    for outcome in outcomes:
        print(outcome.line())
    print(f"{sum(o.passed for o in outcomes)}/{len(outcomes)} threshold rules passed")
    return all(o.passed for o in outcomes)
