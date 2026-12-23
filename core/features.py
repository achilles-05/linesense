"""Turn "latest hour against healthy baseline" into a list of named, readable differences."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BASELINE_MIN, BUFFERS, NAMES, REJECT_LABELS, REJECT_TYPES, WINDOW_MIN


@dataclass(frozen=True)
class Signal:
    label: str
    unit: str
    decimals: int
    group: str            # signals in one group say the same thing, so only the best is shown
    percent: bool = False  # the model sees the percentage change instead of the plain difference


SIGNALS: dict[str, Signal] = {}
for _m in NAMES:
    SIGNALS[f"{_m}_vib"] = Signal(f"{_m} vibration", "mm/s", 2, f"{_m} vibration", True)
    SIGNALS[f"{_m}_temp"] = Signal(f"{_m} motor temperature", "°C", 1, f"{_m} temperature")
    SIGNALS[f"{_m}_speed"] = Signal(f"{_m} running speed", "cans/min", 0, f"{_m} speed", True)
    SIGNALS[f"{_m}_stops"] = Signal(f"{_m} stops", "per hour", 1, f"{_m} stops")
    SIGNALS[f"{_m}_stop"] = Signal(f"{_m} time stopped", "% of time", 1, f"{_m} stops")
    SIGNALS[f"{_m}_starved"] = Signal(
        "Forming waiting for metal" if _m == "Forming" else f"{_m} waiting for cans", "% of time", 1,
        f"{_m} starved")
    SIGNALS[f"{_m}_blocked"] = Signal(f"{_m} blocked by a full buffer", "% of time", 1, f"{_m} blocked")
for _j, (_name, _) in enumerate(BUFFERS, start=1):
    SIGNALS[f"buffer_{_j}"] = Signal(f"Buffer, {_name}", "% full", 0, f"buffer {_j}")
SIGNALS["air_bar"] = Signal("Air pressure", "bar", 2, "air")
SIGNALS["air_low"] = Signal("Air pressure at its low points", "bar", 2, "air")
SIGNALS["bath_c"] = Signal("Wash bath temperature", "°C", 1, "bath")
for _k in REJECT_TYPES:
    _l = REJECT_LABELS[_k]
    SIGNALS[f"rej_{_k}"] = Signal(_l, "per 1,000 cans", 1, _k)
    SIGNALS[f"jump_{_k}"] = Signal(f"{_l}, biggest lasting jump", "per 1,000 cans", 1, _k)
    SIGNALS[f"trend_{_k}"] = Signal(f"{_l}, still rising this hour", "per 1,000 cans", 1, _k)
SIGNALS["vib_trend"] = Signal("Forming vibration, still rising this hour", "%", 1, "Forming vibration")
SIGNALS["hot_spot"] = Signal("Hottest motor against the others", "°C", 1, "hot spot")
SIGNALS["slowest"] = Signal("Biggest speed loss on any machine", "%", 1, "speed loss")
SIGNALS["other_stops"] = Signal("Stops on all machines except Packing", "per hour", 1, "other stops")
KEYS = tuple(SIGNALS)


def _median(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(np.median(x)) if x.size else np.nan


def _lasting_jump(bad: np.ndarray, seen: np.ndarray, first: int) -> float:
    """Largest rise from one 10-minute stretch to the next that is still there 10 minutes later."""
    r, n = (np.concatenate([[0.0], np.cumsum(v, dtype=float)]) for v in (bad, seen))
    t = np.arange(first, len(bad) - 19)
    if not t.size:
        return 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        before, after, later = (1000 * (r[t + b] - r[t + a]) / (n[t + b] - n[t + a])
                                for a, b in ((-10, 0), (0, 10), (10, 20)))
        rise = np.minimum(after, later) - before
    rise = rise[np.isfinite(rise)]
    return float(max(rise.max(), 0.0)) if rise.size else 0.0


def compare(log: pd.DataFrame, now: int | None = None) -> pd.DataFrame:
    """Baseline value, latest value and change for every signal, looking back from minute `now`."""
    now = len(log) if now is None else int(now)
    if now < BASELINE_MIN + WINDOW_MIN:
        raise ValueError("need the two-hour baseline and one more hour before comparing")
    a = {c: log[c].to_numpy()[:now] for c in log.columns if not c.endswith("_state")}
    windows = (slice(0, BASELINE_MIN), slice(now - WINDOW_MIN, now))
    out: dict[str, tuple[float, float]] = {}

    for m in NAMES:
        run = a[f"{m}_run"]
        for var, need in (("vib", 0.9), ("speed", 0.5), ("temp", -1.0)):
            out[f"{m}_{var}"] = tuple(_median(a[f"{m}_{var}"][w][run[w] > need]) for w in windows)
        out[f"{m}_stops"] = tuple(60 * a[f"{m}_stops"][w].mean() for w in windows)
        for var in ("stop", "starved", "blocked"):
            out[f"{m}_{var}"] = tuple(100 * a[f"{m}_{var}"][w].mean() for w in windows)
    for j in range(1, len(BUFFERS) + 1):
        out[f"buffer_{j}"] = tuple(a[f"buffer_{j}"][w].mean() for w in windows)
    out["air_bar"] = tuple(_median(a["air_bar"][w]) for w in windows)
    out["air_low"] = tuple(float(np.nanpercentile(a["air_bar"][w], 10)) for w in windows)
    out["bath_c"] = tuple(_median(a["bath_c"][w]) for w in windows)

    halves = (slice(now - 60, now - 30), slice(now - 30, now))
    seen = a["inspected"]
    for k in REJECT_TYPES:
        bad = a[f"rej_{k}"]
        out[f"rej_{k}"] = tuple(1000 * bad[w].sum() / max(seen[w].sum(), 1) for w in windows)
        out[f"jump_{k}"] = (0.0, _lasting_jump(bad, seen, BASELINE_MIN - 10))
        out[f"trend_{k}"] = tuple(1000 * bad[w].sum() / max(seen[w].sum(), 1) for w in halves)
    shake = [_median(a["Forming_vib"][w][a["Forming_run"][w] > 0.9]) for w in halves]
    out["vib_trend"] = (0.0, 100 * (shake[1] / shake[0] - 1))

    table = pd.DataFrame(out, index=["base", "latest"]).T
    change = table["latest"] - table["base"]
    pct = np.array([k in SIGNALS and SIGNALS[k].percent for k in table.index])
    change[pct] = 100 * (table["latest"][pct] / table["base"][pct] - 1)
    table["change"] = change

    warm = table.loc[[f"{m}_temp" for m in NAMES], "change"]
    table.loc["hot_spot"] = (0.0, warm.max() - warm.median(), warm.max() - warm.median())
    slow = table.loc[[f"{m}_speed" for m in NAMES], "change"].min()
    table.loc["slowest"] = (0.0, slow, slow)
    rest = table.loc[[f"{m}_stops" for m in NAMES if m != "Packing"], ["base", "latest"]].sum()
    table.loc["other_stops"] = (rest["base"], rest["latest"], rest["latest"] - rest["base"])
    table["change"] = table["change"].fillna(0.0)
    return table.loc[list(KEYS)]


def vector(log: pd.DataFrame, now: int | None = None) -> np.ndarray:
    """The model's input: one number per signal."""
    return compare(log, now)["change"].to_numpy(dtype=np.float32)
