"""The blind test: 100 new faulty shifts and 100 new healthy ones, run once.

Three separate steps keep the answers away from the model:
  make     draws fresh random seeds, saves shift logs under anonymous names, and seals the answers in
           another file
  predict  opens only the logs and writes down its ranked guesses
  score    opens the answers and marks the guesses

    python training/5_blind_test.py --round 1 --logs blind_logs

A round that has been scored is never run again. If the model changes, use --round 2 for fresh shifts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.config import FAULT_KEYS, SHIFT_MIN  # noqa: E402
from core.diagnosis import Diagnoser  # noqa: E402
from core.fullspeed import full_speed  # noqa: E402
from core.sim import random_case, simulate  # noqa: E402

FIRST_BLIND_SEED = 10_000_000  # training used seeds below 300,000
_model = None


def make_one(job):
    name, seed, fault, folder = job
    case = random_case(seed, fault)
    if fault is None:
        case["minutes"] = SHIFT_MIN  # healthy shifts are watched from start to finish
    run = simulate(**case)
    run.log.to_parquet(Path(folder) / f"{name}.parquet", index=False)
    return {"shift": name, "seed": seed, "fault": fault or "healthy", "severity": case["severity"] if fault else None,
            "onset": case["onset"] if fault else None, "now": case["minutes"], "machine": run.truth.get("machine", "")}


def predict_one(path):
    global _model
    if _model is None:
        _model = Diagnoser(ROOT / "models")
    log = pd.read_parquet(path)
    d = _model.diagnose(log, top=len(FAULT_KEYS))
    row = {"shift": Path(path).stem, "alarm": d.alarm, "worst_alarm": float(_model.scan(log)["alarm"].max())}
    row.update({f"guess_{i}": c.key for i, c in enumerate(d.causes, 1)})
    row.update({f"share_{i}": round(c.share, 4) for i, c in enumerate(d.causes[:3], 1)})
    return row


def interval(hits, n, z=1.96):
    """95% Wilson interval for a share."""
    p = hits / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(max(mid - half, 0)), 4), round(float(min(mid + half, 1)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--logs", type=Path, required=True, help="where to keep the anonymous shift logs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shifts", type=int, default=100, help="faulty shifts, and the same number of healthy ones")
    a = ap.parse_args()
    out = ROOT / "results" / f"blind_round_{a.round}"
    if (out / "scores.json").exists():
        sys.exit(f"Round {a.round} has already been scored. Use a new round number for fresh shifts.")
    out.mkdir(parents=True, exist_ok=True)
    logs = a.logs / f"round_{a.round}"
    logs.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256((ROOT / "models" / "diagnosis.joblib").read_bytes()).hexdigest()

    # make: 12 or 13 shifts of each fault plus 100 healthy, in random order, with seeds nobody chose
    draw = secrets.SystemRandom()
    faults = list(FAULT_KEYS) * (a.shifts // 8) + draw.sample(FAULT_KEYS, a.shifts % 8)
    kinds = faults + [None] * a.shifts
    draw.shuffle(kinds)
    seeds = draw.sample(range(FIRST_BLIND_SEED, 2_000_000_000), len(kinds))
    jobs = [(f"shift_{i:03d}", s, k, str(logs)) for i, (s, k) in enumerate(zip(seeds, kinds), 1)]
    with ProcessPoolExecutor(a.workers, initializer=full_speed) as pool:
        answers = pd.DataFrame(pool.map(make_one, jobs, chunksize=4))
        answers.to_csv(out / "answers.csv", index=False)
        # predict: sees log files only
        guesses = pd.DataFrame(pool.map(predict_one, sorted(map(str, logs.glob("*.parquet"))), chunksize=4))
    guesses.to_csv(out / "guesses.csv", index=False)

    # score
    t = answers.merge(guesses, on="shift")
    t["fault"] = t["fault"].astype(object)
    f = t[t["fault"] != "healthy"]
    h = t[t["fault"] == "healthy"]
    limit = Diagnoser(ROOT / "models").alarm_limit
    top1 = (f["guess_1"] == f["fault"])
    top3 = f[["guess_1", "guess_2", "guess_3"]].eq(f["fault"], axis=0).any(axis=1)
    spotted = f["alarm"] > limit
    false = h["worst_alarm"] > limit
    bands = pd.cut(f["severity"], [0, 0.4, 0.7, 1.0], labels=["mild", "medium", "severe"])
    age = pd.cut(f["now"] - f["onset"], [0, 60, 120, 480], labels=["under 1 h", "1 to 2 h", "over 2 h"])

    def split(by):
        return {str(k): {"shifts": int(len(i)), "top1": int(top1[i].sum()), "top3": int(top3[i].sum()),
                         "spotted": int(spotted[i].sum())} for k, i in f.groupby(by, observed=True).groups.items()}

    grid = pd.crosstab(f["fault"], f["guess_1"]).reindex(index=list(FAULT_KEYS), columns=list(FAULT_KEYS), fill_value=0)
    scores = {
        "round": a.round, "model_sha256": fingerprint, "fault_shifts": int(len(f)), "healthy_shifts": int(len(h)),
        "top1": int(top1.sum()), "top1_range": interval(top1.sum(), len(f)),
        "top3": int(top3.sum()), "top3_range": interval(top3.sum(), len(f)), "random_guess": 0.125,
        "spotted": int(spotted.sum()), "spotted_range": interval(spotted.sum(), len(f)),
        "healthy_false_alarms": int(false.sum()), "healthy_false_alarm_range": interval(false.sum(), len(h)),
        "top1_when_spotted": [int(top1[spotted].sum()), int(spotted.sum())],
        "by_severity": split(bands), "by_age": split(age), "by_fault": split("fault"),
        "confusion": {"order": list(FAULT_KEYS), "rows_true_columns_guess": grid.to_numpy().tolist()},
    }
    (out / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in scores.items() if k != "confusion"}, indent=1))
    print(grid.to_string())


if __name__ == "__main__":
    main()
