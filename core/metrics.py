"""OEE, downtime Pareto and bottleneck, all worked out from the minute log."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CONSTRAINT, NAMES, RATED_SPEED, REJECT_TYPES

REJ = [f"rej_{k}" for k in REJECT_TYPES]
SUPPLY = "Material supply"


def oee(part: pd.DataFrame) -> dict:
    """OEE = Availability x Performance x Quality, measured at the constraint (Printing).

    Availability: share of planned time Printing was actually running.
    Performance:  cans printed against what the rated speed would give in that running time.
    Quality:      share of inspected cans that passed.
    """
    minutes = len(part)
    running = part[f"{CONSTRAINT}_run"].sum()
    printed = part[f"{CONSTRAINT}_cans"].sum()
    inspected = part["inspected"].sum()
    a = running / minutes if minutes else 0.0
    p = printed / (running * RATED_SPEED) if running else 0.0
    q = 1 - part[REJ].to_numpy().sum() / inspected if inspected else 0.0
    return {"availability": a, "performance": p, "quality": q, "oee": a * p * q}


def oee_over_time(log: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """The same four numbers for the trailing `window` minutes, at every minute that has a full window."""
    roll = log[[f"{CONSTRAINT}_run", f"{CONSTRAINT}_cans", "inspected"]].rolling(window).sum()
    running, printed, inspected = (roll.iloc[:, i] for i in range(3))
    bad = log[REJ].sum(axis=1).rolling(window).sum()
    out = pd.DataFrame({
        "minute": log["minute"],
        "availability": running / window,
        "performance": printed / (running * RATED_SPEED).replace(0, np.nan),
        "quality": 1 - bad / inspected.replace(0, np.nan),
    })
    out["oee"] = out["availability"] * out["performance"] * out["quality"]
    return out.iloc[window - 1:]


def pareto(stops: pd.DataFrame, start: float, end: float, top: int = 7) -> pd.DataFrame:
    """Downtime by machine and kind between two minutes, largest first, with running share."""
    if stops.empty:
        return pd.DataFrame(columns=["cause", "minutes", "count", "share", "running"])
    s = stops[(stops["start"] < end) & (stops["start"] + stops["minutes"] > start)].copy()
    begin = s["start"].clip(lower=start)
    s["minutes"] = (s["start"] + s["minutes"]).clip(upper=end) - begin
    s["cause"] = s["machine"] + ": " + s["kind"]
    t = s.groupby("cause")["minutes"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    t.columns = ["minutes", "count"]
    if len(t) > top:
        rest = t.iloc[top:]
        t = pd.concat([t.iloc[:top], pd.DataFrame({"minutes": [rest["minutes"].sum()],
                                                   "count": [rest["count"].sum()]}, index=["Everything else"])])
    total = t["minutes"].sum()
    t["share"] = 100 * t["minutes"] / total if total else 0.0
    t["running"] = t["share"].cumsum()
    return t.rename_axis("cause").reset_index()


def bottleneck(part: pd.DataFrame) -> tuple[str, pd.Series]:
    """The machine everyone else waits for: the one that spends the least time starved or blocked.

    If Forming itself had no metal for more than 15% of the window, the limit is the supply.
    """
    waiting = pd.Series({m: part[f"{m}_starved"].mean() + part[f"{m}_blocked"].mean() for m in NAMES})
    if part["Forming_starved"].mean() > 0.15:
        return SUPPLY, waiting
    return waiting.idxmin(), waiting
