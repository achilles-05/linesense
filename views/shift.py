"""The shift that the Line and Diagnose pages both look at."""
from __future__ import annotations

import datetime as dt

import numpy as np
import streamlit as st

from core.config import BASELINE_MIN, FAULT_KEYS, FAULTS, SHIFT_MIN, SHIFT_START_H, WINDOW_MIN
from core.diagnosis import Diagnoser
from core.sim import simulate
from views.ui import ROOT

FIRST_LOOK = BASELINE_MIN + WINDOW_MIN
HEALTHY, SURPRISE = "No fault, a healthy shift", "Surprise me"
CHOICES = [HEALTHY] + [FAULTS[k]["name"] for k in FAULT_KEYS] + [SURPRISE]
LEVELS = {"Mild": 0.3, "Medium": 0.6, "Severe": 0.9}


@st.cache_resource(show_spinner="Loading the diagnosis model")
def diagnoser() -> Diagnoser:
    return Diagnoser(ROOT / "models")


@st.cache_data(max_entries=24, show_spinner="Running the shift")
def run_shift(seed: int, fault: str | None, severity: float, onset: float):
    run = simulate(seed, SHIFT_MIN, fault, severity, onset)
    return run.log, run.stops, run.truth


@st.cache_data(max_entries=24, show_spinner="Watching the shift for problems")
def alarms(seed: int, fault: str | None, severity: float, onset: float):
    return diagnoser().scan(run_shift(seed, fault, severity, onset)[0])


# cache_resource keeps the object as it is. cache_data would pickle it, which fails after a live code update.
@st.cache_resource(max_entries=64, show_spinner="Working out the cause")
def diagnosis(seed: int, fault: str | None, severity: float, onset: float, now: int):
    return diagnoser().diagnose(run_shift(seed, fault, severity, onset)[0], now)


def start(choice: str, level: str, seed: int | None = None, onset: float | None = None) -> None:
    """Set up a new shift. Pages read it from the session."""
    rng = np.random.default_rng(seed)
    seed = int(rng.integers(1, 2**31)) if seed is None else seed
    severity = LEVELS[level]
    if choice == SURPRISE:
        fault, severity = str(rng.choice(FAULT_KEYS)), float(rng.uniform(0.35, 1.0))
    else:
        fault = next((k for k in FAULT_KEYS if FAULTS[k]["name"] == choice), None)
    onset = float(rng.integers(150, 241)) if onset is None else onset
    st.session_state.shift = {"seed": seed, "fault": fault, "severity": severity, "onset": onset}
    st.session_state.shift_label, st.session_state.shift_level = choice, level
    st.session_state.revealed = False


def current() -> dict:
    if "shift" not in st.session_state:
        st.session_state.setdefault("now", 330)
        start("Packer jams", "Medium", seed=131, onset=225)  # a clear example to open with
    return st.session_state.shift


def now_minute() -> int:
    current()
    return int(st.session_state.now)


def show_time(key: str) -> None:
    """Point a time slider at the shared time, but only when it shows something else.

    Setting it on every run would send an older time back to a slider the visitor is still moving.
    """
    clock = to_time(now_minute())
    if st.session_state.get(key) != clock:
        st.session_state[key] = clock


def to_time(minute: int) -> dt.time:
    total = SHIFT_START_H * 60 + int(minute)
    return dt.time(total // 60, total % 60)


def to_minute(t: dt.time) -> int:
    return t.hour * 60 + t.minute - SHIFT_START_H * 60
