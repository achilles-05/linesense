"""The line, its machines and its eight faults, described in one place.

Every number here is my own engineering assumption, chosen to be plausible for a
beverage-can line. None of it is plant data.
"""
from __future__ import annotations

from dataclasses import dataclass

LOT = 200          # cans moved together as one unit in the simulation
WARMUP = 30        # minutes simulated first and thrown away, so buffers settle
BASELINE_MIN = 120  # first two hours of a shift, assumed healthy
WINDOW_MIN = 60    # "the latest hour"
SHIFT_MIN = 480    # an eight-hour shift
SHIFT_START_H = 6  # shift starts at 06:00
RATED_SPEED = 2100  # cans/min, rated speed of the constraint (Printing), used in OEE
CONSTRAINT = "Printing"  # slowest machine by design, so OEE is measured here
BATH_SETPOINT = 60.0     # washer bath, deg C
AIR_SETPOINT = 6.3       # compressed-air ring main, bar


@dataclass(frozen=True)
class Machine:
    name: str
    speed: float        # cans/min when running normally
    short_per_h: float  # short stops per running hour
    short_sec: float    # mean length of a short stop, seconds
    long_per_h: float   # breakdowns per running hour
    long_min: float     # mean length of a breakdown, minutes
    temp_rise: float    # motor temperature above ambient at full load, deg C
    vib: float          # vibration at full speed, mm/s RMS


MACHINES = (
    Machine("Forming",    2200, 3.0, 25, 0.22, 5.0, 38, 2.8),
    Machine("Washing",    2400, 0.6, 30, 0.07, 6.0, 22, 1.2),
    Machine("Printing",   2000, 2.5, 28, 0.18, 5.0, 32, 1.8),
    Machine("Inspection", 2500, 1.0, 15, 0.05, 4.0, 12, 0.6),
    Machine("Packing",    2300, 3.5, 30, 0.20, 4.0, 26, 2.2),
)
NAMES = tuple(m.name for m in MACHINES)

# Buffer i sits after machine i. Sizes are in cans, two and a half to four minutes of flow.
BUFFERS = (
    ("Forming to Washing", 6000),
    ("Washing to Printing", 8000),
    ("Printing to Inspection", 5000),
    ("Inspection to Packing", 6000),
)

REJECT_TYPES = ("dent", "contam", "print")
REJECT_LABELS = {"dent": "Dents", "contam": "Contamination", "print": "Print defects"}
BASE_REJECT = {"dent": 0.0025, "contam": 0.0020, "print": 0.0025}  # share of cans

STATES = ("Running", "Stopped", "Starved", "Blocked")
SHORT_STOP_LIMIT = 2.0  # minutes; anything longer is logged as a breakdown

FAULTS = {
    "worn_tool": {
        "name": "Worn forming tool",
        "pattern": "Forming vibration and dents climb slowly together.",
        "action": "Stop Forming at the next break, inspect the punch and dies, and change the worn "
                  "tool. Hold cans made since the rise began for a dent check.",
    },
    "low_air": {
        "name": "Low air pressure",
        "pattern": "Air pressure sags and short stops rise on several machines at once.",
        "action": "Check the compressor and walk the ring main for leaks. Bring the header back to "
                  "6.3 bar before touching any single machine.",
    },
    "cold_washer": {
        "name": "Washer too cold",
        "pattern": "Wash bath cools and contamination rises.",
        "action": "Check the washer heater and its temperature control. Bring the bath back to "
                  "60 °C and re-wash or hold cans made while it was cold.",
    },
    "misprint": {
        "name": "Printer misaligned",
        "pattern": "Print rejects jump suddenly and stay high.",
        "action": "Stop Printing, re-register the plates, and check the first cans by eye before "
                  "going back to full speed.",
    },
    "camera_drift": {
        "name": "Inspection camera drift",
        "pattern": "Rejects climb but no machine changes.",
        "action": "Leave the machines alone. Clean the lens, run known-good reference cans through "
                  "the camera and recalibrate it. Recheck recent rejects by hand.",
    },
    "packer_jam": {
        "name": "Packer jams",
        "pattern": "Packing keeps stopping and the buffers before it fill.",
        "action": "Clear the packer infeed, then check guide rails and carton feed. Slow the "
                  "machines upstream until the buffers drain.",
    },
    "motor_heat": {
        "name": "Motor overheating",
        "pattern": "One motor heats up and that machine slows down.",
        "action": "Reduce load on the hot machine, check its cooling fan, lubrication and current "
                  "draw, and plan a motor swap if it does not cool.",
    },
    "no_material": {
        "name": "Material shortage",
        "pattern": "Forming runs out of metal and the buffers after it drain.",
        "action": "Call stores for metal now and check the feed into Forming. Run slower and steady "
                  "instead of stopping and starting.",
    },
}
FAULT_KEYS = tuple(FAULTS)


def clock(minute: float) -> str:
    """Minute of the shift as a wall-clock time."""
    total = SHIFT_START_H * 60 + int(round(minute))
    return f"{(total // 60) % 24:02d}:{total % 60:02d}"
