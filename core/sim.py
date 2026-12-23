"""A five-machine can line in SimPy, with sensors, random stoppages and eight optional faults.

Cans move in lots of 200. Each machine takes a lot from the buffer before it, works on it for one
cycle, and puts it in the buffer after it. Machines stop at random, wait when the buffer before them
is empty (starved) and wait when the buffer after them is full (blocked). Faults change the physical
conditions, and the effects then spread along the line on their own.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
import simpy
from scipy.signal import lfilter

from .config import (AIR_SETPOINT, BASE_REJECT, BASELINE_MIN, BATH_SETPOINT, BUFFERS, FAULT_KEYS, LOT,
                     MACHINES, NAMES, REJECT_TYPES, SHIFT_MIN, SHORT_STOP_LIMIT, STATES, WARMUP)

FORM, WASH, PRINT, INSPECT, PACK = range(5)
PNEUMATIC = (FORM, PRINT, PACK)  # machines whose clamps and grippers run on compressed air


@dataclass
class Run:
    log: pd.DataFrame    # one row per minute of the shift
    stops: pd.DataFrame  # one row per stoppage
    truth: dict          # what was really wrong; the diagnosis never sees this


class Buffer:
    """A first-in, first-out buffer between one machine and the next.

    simpy.Store would do the same job, but it schedules an event for every lot, even when nobody has
    to wait. This one only schedules an event when a machine really waits, which is several times faster.
    """

    def __init__(self, env, capacity):
        self.env, self.capacity = env, capacity
        self.items = deque()
        self.taker = self.giver = None  # events of a machine waiting to take or to give

    def take(self):
        lot = self.items.popleft()
        if self.giver is not None:
            waiting, self.giver = self.giver, None
            waiting.succeed()
        return lot

    def give(self, lot):
        self.items.append(lot)
        if self.taker is not None:
            waiting, self.taker = self.taker, None
            waiting.succeed()

    def until_ready(self):
        self.taker = self.env.event()
        return self.taker

    def until_space(self):
        self.giver = self.env.event()
        return self.giver


def _wander(rng, n, size, memory):
    """Slow random drift: typical size `size`, forgotten after about `memory` minutes."""
    a = np.exp(-1 / memory)
    steps = rng.normal(0, size * np.sqrt(1 - a * a), n)
    steps[0] = rng.normal(0, size)
    return lfilter([1.0], [1.0, -a], steps)


def _share(intervals, edges):
    """Minutes spent inside `intervals` during each one-minute slot."""
    if not intervals:
        return np.zeros(len(edges) - 1)
    a = np.asarray(intervals, dtype=float)
    length = np.cumsum(a[:, 1] - a[:, 0])
    total = np.empty(a.size)
    total[0::2], total[1::2] = np.concatenate([[0.0], length[:-1]]), length
    return np.diff(np.interp(edges, a.ravel(), total))


def _merge(gaps):
    out = []
    for start, end in sorted(gaps):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


class _Conditions:
    """Speeds, stop rates, reject rates and sensor levels for every minute of one run."""

    def __init__(self, rng, n):
        def spread(sigma, size=None):
            return rng.lognormal(0, sigma, size)

        self.rng, self.n, self.t = rng, n, np.arange(n)
        ones = np.ones(n)
        # Each run is a slightly different line: no two shifts have the same normal.
        self.speed = np.array([m.speed * rng.normal(1, 0.012) * ones for m in MACHINES])
        self.short_rate = np.array([m.short_per_h / 60 * spread(0.25) * ones for m in MACHINES])
        self.short_len = np.array([m.short_sec / 60 * spread(0.15) * ones for m in MACHINES])
        self.long_rate = np.array([m.long_per_h / 60 * spread(0.30) * ones for m in MACHINES])
        self.long_len = np.array([m.long_min * ones for m in MACHINES])
        self.reject = {k: BASE_REJECT[k] * spread(0.25) * np.exp(_wander(rng, n, 0.22, 15))
                       for k in REJECT_TYPES}
        self.false_reject = {k: np.zeros(n) for k in REJECT_TYPES}
        self.vib = np.array([m.vib * rng.normal(1, 0.08) * np.exp(_wander(rng, n, 0.05, 20))
                             for m in MACHINES])
        self.heat = np.zeros((len(MACHINES), n))
        self.ambient = (24 + rng.normal(0, 2) + _wander(rng, n, 0.6, 60)
                        + rng.uniform(0, 3) * np.sin(2 * np.pi * (self.t / 720 + rng.uniform())))
        self.air = (AIR_SETPOINT + rng.normal(0, 0.05) + _wander(rng, n, 0.04, 10)
                    + 0.06 * np.sin(2 * np.pi * (self.t / rng.uniform(6, 14) + rng.uniform())))
        self.bath = (BATH_SETPOINT + rng.normal(0, 0.6) + _wander(rng, n, 0.5, 20)
                     + 0.4 * np.sin(2 * np.pi * (self.t / rng.uniform(12, 25) + rng.uniform())))
        self.gaps = []  # times when no metal reaches Forming
        when = rng.uniform(20, 90)
        while when < n:  # ordinary coil changes, usually hidden by the metal already waiting
            self.gaps.append([when, when + rng.exponential(0.8)])
            when += rng.uniform(80, 120)

    # Everyday disturbances. They look a little like faults but fade on their own.
    def nuisance(self):
        rng, t, n = self.rng, self.t, self.n
        for _ in range(rng.poisson(n / 200)):
            start = rng.uniform(0, n)
            kind = rng.integers(9)

            def bump(low, high):
                return (t >= start) & (t < start + rng.uniform(low, high))

            if kind == 0:    # someone uses a lot of air for a while
                self.air -= rng.uniform(0.2, 0.5) * bump(5, 15)
            elif kind == 1:  # cold water top-up, then the bath recovers
                self.bath -= rng.uniform(1.5, 4) * np.where(t >= start, np.exp(-(t - start) / 10), 0)
            elif kind == 2:  # slow coil change
                self.gaps.append([start, start + rng.uniform(3, 8)])
            elif kind == 3:  # splash or dirty tray
                self.reject["contam"] = self.reject["contam"] * (1 + rng.uniform(0.8, 2) * bump(5, 12))
            elif kind == 4:  # a patch of poor cartons
                self.short_rate[PACK] *= 1 + rng.uniform(1, 2.5) * bump(10, 20)
            elif kind == 5:  # a motor runs warm for a while
                self.heat[rng.integers(5)] += rng.uniform(4, 10) * bump(20, 30)
            elif kind == 6:  # rough running
                self.vib[rng.choice([FORM, PRINT, PACK])] *= 1 + rng.uniform(0.12, 0.3) * bump(10, 20)
            elif kind == 7:  # short print smudge
                self.reject["print"] = self.reject["print"] * (1 + rng.uniform(0.8, 2) * bump(3, 10))
            else:            # one long, unlucky breakdown
                m = rng.integers(5)
                k = int(min(start, n - 1))
                self.long_rate[m, k:k + 3] = 5.0
                self.long_len[m, k:k + 3] = rng.uniform(8, 16)

    def fault(self, key, severity, start):
        """Apply one fault from minute `start` on. `severity` runs from 0 (nothing) to 1 (severe)."""
        rng, s = self.rng, severity
        age = np.clip(self.t - start, 0, None).astype(float)
        on = self.t >= start
        extra = {}
        if key == "worn_tool":
            wear = np.clip(age / rng.uniform(90, 240), 0, 1.3)
            self.vib[FORM] *= 1 + 0.9 * s * wear
            self.reject["dent"] = self.reject["dent"] + 0.016 * s * wear ** 1.3
            self.short_rate[FORM] *= 1 + 0.6 * s * wear
        elif key == "low_air":
            self.air -= 1.6 * s * (1 - np.exp(-age / rng.uniform(5, 30)))
        elif key == "cold_washer":
            self.bath -= 14 * s * (1 - np.exp(-age / rng.uniform(10, 40)))
        elif key == "misprint":
            self.reject["print"] = self.reject["print"] + 0.022 * s * on
        elif key == "camera_drift":
            total = 0.024 * s * np.clip(age / rng.uniform(40, 180), 0, 1)
            mix = rng.dirichlet([1.5, 1.5, 1.5])
            for k, part in zip(REJECT_TYPES, mix):
                self.false_reject[k] = total * part
        elif key == "packer_jam":
            self.short_rate[PACK] *= 1 + 6 * s * on
            self.short_len[PACK] *= 1 + 1.5 * s * on
            self.long_rate[PACK] += 3 * s / 60 * on
        elif key == "motor_heat":
            m = int(rng.choice([FORM, PRINT, PACK]))
            self.heat[m] += 38 * s * (1 - np.exp(-age / rng.uniform(20, 60)))
            extra["machine"] = NAMES[m]
        elif key == "no_material":
            gap = 2 + 6 * s
            share = 0.55 * s
            when = start + rng.exponential(3)
            while when < self.n:
                length = rng.gamma(3, gap / 3)
                self.gaps.append([when, when + length])
                when += length + rng.gamma(2, gap * (1 - share) / share / 2)
        else:
            raise ValueError(f"unknown fault: {key}")
        return extra

    def couple(self):
        """Physical links that hold for faults and everyday disturbances alike."""
        shortfall = np.clip(6.1 - self.air, 0, None)
        for m in PNEUMATIC:
            self.short_rate[m] *= 1 + 3.0 * shortfall                      # weak air, more short stops
        self.reject["contam"] = self.reject["contam"] + 0.0012 * np.clip(57.5 - self.bath, 0, None)
        self.speed *= 1 - 0.010 * np.clip(self.heat - 6, 0, 40)            # hot motors run slower
        self.gaps = _merge(self.gaps)


def simulate(seed, minutes=SHIFT_MIN, fault=None, severity=0.6, onset=240, nuisance=True) -> Run:
    """Run one shift. `onset` is the minute of the shift at which the fault starts."""
    rng = np.random.default_rng(seed)
    n = WARMUP + int(minutes) + 2
    c = _Conditions(rng, n)
    if nuisance:
        c.nuisance()
    truth = {"fault": fault, "severity": None, "onset": None, "seed": seed}
    if fault:
        truth.update(severity=float(severity), onset=float(onset))
        truth.update(c.fault(fault, float(severity), WARMUP + float(onset)))
    c.couple()

    env = simpy.Environment()
    metal = Buffer(env, 3000 // LOT)  # metal already waiting at Forming
    buffers = [Buffer(env, size // LOT) for _, size in BUFFERS]
    stopped, starved, blocked = ([[] for _ in MACHINES] for _ in range(3))
    waiting = [None] * len(MACHINES)  # the wait each machine is in right now, if any
    finished = [[] for _ in MACHINES]
    cycles = [[] for _ in MACHINES]
    seen, levels = [], []

    def supply():
        j, feed = 0, LOT / 3200
        while True:
            now = env.now
            while j < len(c.gaps) and c.gaps[j][1] <= now:
                j += 1
            if j < len(c.gaps) and c.gaps[j][0] <= now:
                yield env.timeout(c.gaps[j][1] - now)
                continue
            yield env.timeout(feed)
            while len(metal.items) >= metal.capacity:
                yield metal.until_space()
            metal.give([0, 0, 0])  # will hold the minutes of forming, washing and printing

    def machine(i):
        source = metal if i == 0 else buffers[i - 1]
        target = buffers[i] if i < len(buffers) else None
        speed, short_rate, long_rate = c.speed[i], c.short_rate[i], c.long_rate[i]
        short_left, long_left = rng.exponential(), rng.exponential()
        while True:
            now = env.now
            if not source.items:
                waiting[i] = (starved, now)
                while not source.items:
                    yield source.until_ready()
                if env.now > now:
                    starved[i].append((now, env.now))
                waiting[i] = None
                now = env.now
            lot = source.take()
            k = int(now)
            cycle = LOT / speed[k] * (1 + 0.03 * rng.standard_normal())
            short_left -= short_rate[k] * cycle
            long_left -= long_rate[k] * cycle
            pause = 0.0
            if short_left <= 0:
                pause += rng.gamma(2, c.short_len[i, k] / 2)
                short_left = rng.exponential()
            if long_left <= 0:
                pause += 2 + rng.gamma(2, max(c.long_len[i, k] - 2, 0.5) / 2)
                long_left = rng.exponential()
            if pause:
                waiting[i] = (stopped, now)
                yield env.timeout(pause)
                stopped[i].append((now, env.now))
                waiting[i] = None
            yield env.timeout(cycle)
            now = env.now
            finished[i].append(now)
            cycles[i].append(cycle)
            if i < INSPECT:
                lot[i] = int(now)
            elif i == INSPECT:
                seen.append((now, *lot))
            if target is not None:
                if len(target.items) >= target.capacity:
                    waiting[i] = (blocked, now)
                    while len(target.items) >= target.capacity:
                        yield target.until_space()
                    if env.now > now:
                        blocked[i].append((now, env.now))
                    waiting[i] = None
                target.give(lot)

    def watch_buffers():
        yield env.timeout(0.5)
        while True:
            levels.append([len(b.items) / b.capacity for b in buffers])
            yield env.timeout(1)

    env.process(supply())
    for i in range(len(MACHINES)):
        env.process(machine(i))
    env.process(watch_buffers())
    end = WARMUP + int(minutes)
    env.run(until=end)
    for i, state in enumerate(waiting):  # close waits still open when the log ends
        if state and end > state[1]:
            state[0][i].append((state[1], end))

    return Run(*_record(c, rng, end, stopped, starved, blocked, finished, cycles, seen, levels), truth)


def _record(c, rng, end, stopped, starved, blocked, finished, cycles, seen, levels):
    """Turn simulation events into what a plant would log: one row per minute, one row per stop."""
    edges = np.arange(end + 1)
    keep = slice(WARMUP, end)
    cols = {"minute": np.arange(end - WARMUP)}
    for i, m in enumerate(MACHINES):
        stop, starve, block = (_share(x[i], edges) for x in (stopped, starved, blocked))
        run = np.clip(1 - stop - starve - block, 0, 1)
        slot = np.minimum(np.asarray(finished[i], dtype=int), end - 1)
        lots = np.bincount(slot, minlength=end)
        with np.errstate(invalid="ignore", divide="ignore"):
            speed = LOT * lots / np.bincount(slot, weights=cycles[i], minlength=end)
        load = run * c.speed[i, :end] / m.speed
        a = np.exp(-1 / 25)
        warm = lfilter([1 - a], [1, -a], m.temp_rise * load, zi=[a * m.temp_rise * 0.9])[0]
        temp = c.ambient[:end] + warm + c.heat[i, :end] + _wander(rng, end, 0.7, 15) + rng.normal(0, 0.4, end)
        shake = c.vib[i, :end] * (0.35 + 0.65 * c.speed[i, :end] / m.speed)
        vib = run * shake + (1 - run) * 0.12 + rng.normal(0, 0.04, end)
        shares = np.array([run, stop, starve, block])
        begun = np.bincount([int(s) for s, _ in stopped[i]], minlength=end) if stopped[i] else np.zeros(end)
        cols.update({
            f"{m.name}_state": np.array(STATES)[shares.argmax(axis=0)][keep],
            f"{m.name}_run": run[keep], f"{m.name}_stop": stop[keep],
            f"{m.name}_starved": starve[keep], f"{m.name}_blocked": block[keep],
            f"{m.name}_stops": begun[:end][keep].astype(int),
            f"{m.name}_cans": (lots * LOT)[keep], f"{m.name}_speed": speed[keep],
            f"{m.name}_temp": temp[keep], f"{m.name}_vib": np.clip(vib, 0.02, None)[keep],
        })
    level = np.asarray(levels)[:end]
    for j in range(len(BUFFERS)):
        cols[f"buffer_{j + 1}"] = 100 * level[keep, j]
    cols["air_bar"] = (c.air[:end] + rng.normal(0, 0.03, end))[keep]
    cols["bath_c"] = (c.bath[:end] + rng.normal(0, 0.15, end))[keep]

    lots = np.asarray(seen)
    when, made = np.minimum(lots[:, 0].astype(int), end - 1), lots[:, 1:].astype(int)
    cols["inspected"] = (np.bincount(when, minlength=end) * LOT)[keep]
    for j, kind in enumerate(REJECT_TYPES):
        chance = np.clip(c.reject[kind][made[:, j]] + c.false_reject[kind][when], 0, 0.5)
        found = rng.binomial(LOT, chance)
        cols[f"rej_{kind}"] = np.bincount(when, weights=found, minlength=end)[keep].astype(int)
    log = pd.DataFrame(cols)

    # Now and then a sensor goes quiet for a while, as they do.
    if rng.random() < 0.15:
        sensor = rng.choice(["air_bar", "bath_c"] + [f"{n}_{v}" for n in NAMES for v in ("temp", "vib")])
        start, length = rng.integers(0, len(log)), rng.integers(5, 25)
        log.loc[start:start + length, sensor] = np.nan

    rows = []
    for i, m in enumerate(MACHINES):
        for begin, finish in stopped[i]:
            if finish > WARMUP:
                begin = max(begin, WARMUP)
                kind = "short stops" if finish - begin < SHORT_STOP_LIMIT else "breakdowns"
                rows.append((m.name, kind, begin - WARMUP, finish - begin))
    for begin, finish in starved[FORM]:
        if finish > WARMUP and finish - begin > 0.1:
            begin = max(begin, WARMUP)
            rows.append(("Forming", "no material", begin - WARMUP, finish - begin))
    stops = pd.DataFrame(rows, columns=["machine", "kind", "start", "minutes"]).sort_values("start")
    return log, stops.reset_index(drop=True)


def random_case(seed, fault):
    """Settings for one training or test run: how bad, when it began, and when we look."""
    rng = np.random.default_rng([seed, 77])
    now = int(rng.integers(180, SHIFT_MIN + 1))
    return {"seed": seed, "minutes": now, "fault": fault,
            "severity": float(rng.uniform(0.15, 1.0)),
            "onset": float(rng.uniform(BASELINE_MIN, now - 20))}


__all__ = ["Run", "simulate", "random_case", "FAULT_KEYS"]
