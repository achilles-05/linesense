"""Spot a problem, rank the likely causes and show the signals behind each one."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import BASELINE_MIN, FAULTS, WINDOW_MIN
from .features import KEYS, SIGNALS, compare, vector


def contributions(forest, x: np.ndarray) -> np.ndarray:
    """How far each signal pushed each cause up or down, averaged over the trees.

    Follows the reading down every tree and credits each change in probability to the signal that
    was tested there. Starting average plus all contributions equals the forest's answer exactly.
    """
    x = np.asarray(x, dtype=np.float32).ravel()
    total = np.zeros((x.size, len(forest.classes_)))
    for tree in (e.tree_ for e in forest.estimators_):
        left, right, feature, cut = tree.children_left, tree.children_right, tree.feature, tree.threshold
        value = tree.value[:, 0, :]
        node = 0
        here = value[0] / value[0].sum()
        while left[node] != -1:
            f = feature[node]
            node = left[node] if x[f] <= cut[node] else right[node]
            nxt = value[node] / value[node].sum()
            total[f] += nxt - here
            here = nxt
    return total / len(forest.estimators_)


@dataclass
class Evidence:
    key: str
    label: str
    base: float
    latest: float
    change: float
    unit: str
    decimals: int
    swing: float   # change measured in "usual healthy variation"

    @property
    def moved(self) -> bool:
        return abs(self.swing) >= 2.0


@dataclass
class Cause:
    key: str
    name: str
    share: float   # the forest's vote for this cause, 0 to 1
    pattern: str
    action: str
    evidence: list[Evidence]


@dataclass
class Diagnosis:
    alarm: float        # 0 to 1
    alarm_limit: float
    causes: list[Cause]
    table: pd.DataFrame

    @property
    def problem(self) -> bool:
        return self.alarm > self.alarm_limit


class Diagnoser:
    def __init__(self, folder: str | Path):
        kit = joblib.load(Path(folder) / "diagnosis.joblib")
        assert tuple(kit["signals"]) == KEYS, "model and code disagree about the signals"
        self.cause_model, self.alarm_model = kit["cause_model"], kit["alarm_model"]
        self.alarm_limit = kit["alarm_limit"]
        self.usual, self.spread = kit["healthy_mean"], kit["healthy_std"]

    def _alarm(self, X: np.ndarray) -> np.ndarray:
        return self.alarm_model.predict_proba(X)[:, list(self.alarm_model.classes_).index(1)]

    def diagnose(self, log: pd.DataFrame, now: int | None = None, top: int = 3) -> Diagnosis:
        table = compare(log, now)
        x = table["change"].to_numpy(dtype=np.float32)[None]
        table["swing"] = (x[0] - self.usual) / self.spread
        votes = self.cause_model.predict_proba(x)[0]
        push = contributions(self.cause_model, x)
        causes = []
        for c in np.argsort(votes)[::-1][:top]:
            key = self.cause_model.classes_[c]
            f = FAULTS[key]
            causes.append(Cause(key, f["name"], float(votes[c]), f["pattern"], f["action"],
                                self._evidence(table, push[:, c])))
        return Diagnosis(float(self._alarm(x)[0]), self.alarm_limit, causes, table)

    @staticmethod
    def _evidence(table: pd.DataFrame, push: np.ndarray, most: int = 3) -> list[Evidence]:
        """The signals that argued hardest for this cause, one per group.

        Signals that really moved come first. Unchanged ones fill the gaps, because "this did not change"
        is evidence too: it is how camera drift is told apart from a worn tool or a cold washer.
        """
        moved, still, groups = [], [], set()
        for i in np.argsort(push)[::-1]:
            signal = SIGNALS[KEYS[i]]
            if push[i] <= 0:
                break
            if signal.group in groups:
                continue
            groups.add(signal.group)
            row = table.iloc[i]
            e = Evidence(KEYS[i], signal.label, row["base"], row["latest"], row["change"],
                         signal.unit, signal.decimals, row["swing"])
            (moved if e.moved else still).append(e)
        return (moved[:most] + still)[:most]

    def scan(self, log: pd.DataFrame, until: int | None = None, step: int = 5) -> pd.DataFrame:
        """Alarm level through the shift, checked every `step` minutes."""
        until = len(log) if until is None else int(until)
        times = np.arange(BASELINE_MIN + WINDOW_MIN, until + 1, step)
        if not times.size:
            return pd.DataFrame({"minute": [], "alarm": []})
        return pd.DataFrame({"minute": times, "alarm": self._alarm(np.array([vector(log, t) for t in times]))})
