"""Simulate the training shifts: 2,000 with a fault and 1,000 healthy.

    python training/3_simulate_training_runs.py --per-fault 250 --healthy 1000 --out data/train.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import FAULT_KEYS  # noqa: E402
from core.features import KEYS, vector  # noqa: E402
from core.fullspeed import full_speed  # noqa: E402
from core.sim import random_case, simulate  # noqa: E402

HEALTHY_FIRST_SEED = 100_000


def one(job):
    seed, fault = job
    case = random_case(seed, fault)
    run = simulate(**case)
    return {"seed": seed, "fault": fault or "healthy", "severity": case["severity"], "onset": case["onset"],
            "now": case["minutes"], "machine": run.truth.get("machine", ""),
            **dict(zip(KEYS, vector(run.log).tolist()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-fault", type=int, default=250)
    ap.add_argument("--healthy", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("data/train.parquet"))
    a = ap.parse_args()
    jobs = [(i, FAULT_KEYS[i % 8]) for i in range(8 * a.per_fault)]
    jobs += [(HEALTHY_FIRST_SEED + i, None) for i in range(a.healthy)]
    start = time.perf_counter()
    with ProcessPoolExecutor(a.workers, initializer=full_speed) as pool:
        rows = list(pool.map(one, jobs, chunksize=8))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(a.out, index=False)
    print(f"{len(rows)} shifts in {time.perf_counter() - start:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
