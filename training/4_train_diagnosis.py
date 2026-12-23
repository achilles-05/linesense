"""Train the root-cause finder and the alarm, using training shifts only.

    python training/4_train_diagnosis.py --data data/train.parquet --out models
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.fullspeed import full_speed  # noqa: E402

full_speed()  # before the heavy imports, which are slow in battery-saving mode

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

from core.config import BASELINE_MIN, FAULT_KEYS, SHIFT_MIN, WINDOW_MIN  # noqa: E402
from core.features import KEYS, vector  # noqa: E402
from core.sim import simulate  # noqa: E402

CALIBRATION_FIRST_SEED = 200_000  # healthy shifts used only to set the alarm level
FALSE_ALARM_SHARE = 0.05          # aim: 1 healthy shift in 20 raises a false alarm


def look_through(seed):
    """Every five-minute look at one healthy shift."""
    log = simulate(seed, SHIFT_MIN).log
    return np.array([vector(log, t) for t in range(BASELINE_MIN + WINDOW_MIN, SHIFT_MIN + 1, 5)])


def ranked(probability, classes, truth):
    order = np.argsort(-probability, axis=1)
    hit = classes[order] == truth[:, None]
    return hit[:, 0].mean(), hit[:, :3].any(axis=1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/train.parquet"))
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--calibration-shifts", type=int, default=200)
    a = ap.parse_args()
    d = pd.read_parquet(a.data)
    names = d["fault"].to_numpy(dtype=object).astype(str)
    X = d[list(KEYS)].to_numpy(dtype=np.float32)
    faulty = names != "healthy"
    start = time.perf_counter()

    # Pick forest settings by five-fold cross-validation on the training shifts.
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    tried = []
    for leaf in (1, 3):
        for share in ("sqrt", 0.3):
            forest = RandomForestClassifier(300, min_samples_leaf=leaf, max_features=share,
                                            random_state=0, n_jobs=a.workers)
            p = cross_val_predict(forest, X[faulty], names[faulty], cv=folds, method="predict_proba")
            classes = np.array(sorted(FAULT_KEYS))
            top1, top3 = ranked(p, classes, names[faulty])
            loss = -np.log(np.clip(p[np.arange(len(p)), np.searchsorted(classes, names[faulty])], 1e-3, 1)).mean()
            tried.append({"min_samples_leaf": leaf, "max_features": share, "top1": round(float(top1), 4),
                          "top3": round(float(top3), 4), "log_loss": round(float(loss), 4)})
            print(tried[-1], flush=True)
    best = min(tried, key=lambda r: r["log_loss"])
    chosen = {k: best[k] for k in ("min_samples_leaf", "max_features")}
    cause = RandomForestClassifier(400, random_state=0, n_jobs=a.workers, **chosen).fit(X[faulty], names[faulty])

    # A second forest answers the first question: is anything wrong at all?
    alarm = RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", oob_score=True,
                                   random_state=0, n_jobs=a.workers).fit(X, faulty.astype(int))
    seeds = range(CALIBRATION_FIRST_SEED, CALIBRATION_FIRST_SEED + a.calibration_shifts)
    with ProcessPoolExecutor(a.workers, initializer=full_speed) as pool:
        looks = list(pool.map(look_through, seeds, chunksize=4))
    worst = np.array([alarm.predict_proba(v)[:, 1].max() for v in looks])
    limit = float(np.quantile(worst, 1 - FALSE_ALARM_SHARE))
    spotted = float((alarm.oob_decision_function_[faulty, 1] > limit).mean())

    healthy = X[~faulty]
    cause.n_jobs = alarm.n_jobs = 1  # one reading at a time is faster without threads
    a.out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"cause_model": cause, "alarm_model": alarm, "alarm_limit": limit, "signals": list(KEYS),
                 "healthy_mean": healthy.mean(0), "healthy_std": healthy.std(0) + 1e-9},
                a.out / "diagnosis.joblib", compress=3)
    info = {"training_fault_shifts": int(faulty.sum()), "training_healthy_shifts": int((~faulty).sum()),
            "signals": len(KEYS), "trees": 400, "settings_tried": tried, "settings_used": chosen,
            "cross_validated_top1": best["top1"], "cross_validated_top3": best["top3"],
            "alarm_limit": round(limit, 4), "alarm_calibration_shifts": a.calibration_shifts,
            "alarm_false_alarm_aim": FALSE_ALARM_SHARE, "alarm_spotted_out_of_bag": round(spotted, 4),
            "scikit_learn": sklearn.__version__, "seconds": round(time.perf_counter() - start, 1)}
    (a.out / "diagnosis_meta.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "settings_tried"}, indent=1))
    print("file MB", round((a.out / "diagnosis.joblib").stat().st_size / 1e6, 1))


if __name__ == "__main__":
    main()
