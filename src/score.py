"""Score a micro-loan with the scorecard exported by the notebook (models/scorecard.json).

    from score import score
    score({"share_late7_prev": 0.0, "last_late": 0, "days_since_prev_maturity": 2, "mean_gap_prev": 3,
           "amount": 200_000, "branch": "BR04"})
    # -> {"score": ..., "risk_class": ..., "pd": ..., "points": {...}, "bins": {...}}

A missing value (None or NaN), such as a first loan with no repayment history, falls in the "Missing" class.
A categorical variable (the branch group) is read from its raw input (the branch code) through the exported
branch-to-group table; a branch missing from that table, such as a new one, also falls in the "Missing" class.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "models" / "scorecard.json"
MISSING = "Missing"


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def bin_label(value: Any, edges: list[float]) -> str:
    """Label of the right-closed bin holding value, written as pandas writes it: '(-inf, 0.0]', '(3.0, 8.0]', ..."""
    if _is_missing(value):
        return MISSING
    v = float(value)
    bounds = [-math.inf, *edges, math.inf]
    for left, right in zip(bounds[:-1], bounds[1:]):
        if left < v <= right:
            return f"({float(left)}, {float(right)}]"
    raise ValueError(f"value {value!r} falls in no bin")  # unreachable for finite values


@dataclass(frozen=True)
class Scorecard:
    spec: dict

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH) -> "Scorecard":
        return cls(json.loads(Path(path).read_text()))

    @property
    def variables(self) -> list[str]:
        return list(self.spec["variables"])

    @property
    def inputs(self) -> list[str]:
        """Keys a loan must carry: the variable itself, or the raw input of a categorical variable (e.g. 'branch')."""
        return [v.get("input", f) for f, v in self.spec["variables"].items()]

    def _lookup(self, variable: str, loan: Mapping[str, Any]) -> tuple[str, dict | None]:
        v = self.spec["variables"][variable]
        if "groups" in v:
            raw = loan[v["input"]]
            label = MISSING if _is_missing(raw) else v["groups"].get(str(raw), MISSING)
        else:
            label = bin_label(loan[variable], v["edges"])
        row = next((c for c in v["classes"] if c["bin"] == label), None)  # a class unseen in training scores 0
        return label, row

    def risk_class(self, score: float) -> str:
        cuts, labels = self.spec["risk_classes"]["cuts"], self.spec["risk_classes"]["labels"]
        # same as pd.cut(score, [-inf, *cuts, inf], labels=["E", "D", "C", "B", "A"]): right-closed
        for cut, label in zip(cuts, labels):
            if score <= cut:
                return label
        return labels[-1]

    def score(self, loan: Mapping[str, Any]) -> dict:
        """Points per variable, total score, risk class (A best, E worst) and probability of a 7+ day delay."""
        missing = [f for f in self.inputs if f not in loan]
        if missing:
            raise KeyError(f"missing variables: {', '.join(missing)} (use None for an unknown value)")
        points, bins, logit = {}, {}, self.spec["intercept"]
        for f in self.variables:
            label, row = self._lookup(f, loan)
            bins[f] = label
            points[f] = row["points"] if row else 0
            logit += self.spec["variables"][f]["coef"] * (row["woe"] if row else 0.0)
        total = self.spec["base_points"] + sum(points.values())
        return {
            "score": total,
            "risk_class": self.risk_class(total),
            "pd": 1 / (1 + math.exp(-logit)),
            "points": points,
            "bins": bins,
        }

    # vectorised versions, used to check the export against the notebook
    def score_frame(self, df):
        return df.apply(lambda r: self.score(r)["score"], axis=1).astype(float)

    def pd_frame(self, df):
        return df.apply(lambda r: self.score(r)["pd"], axis=1)


@lru_cache(maxsize=None)
def _default() -> Scorecard:
    return Scorecard.load(DEFAULT_PATH)


def score(loan: Mapping[str, Any]) -> dict:
    """Score one loan with the scorecard in models/scorecard.json. See Scorecard.score."""
    return _default().score(loan)
