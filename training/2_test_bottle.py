"""Run the bottle inspector on the 83 test photos, once.

The threshold was fixed in step 1 from held-back good bottles. This script refuses to run a second time.

    python training/2_test_bottle.py --data path/to/bottle
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.fullspeed import full_speed  # noqa: E402
from core.inspector import SIZE, Inspector  # noqa: E402


def interval(hits, n, z=1.96):
    """95% Wilson interval for a share."""
    p = hits / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(max(mid - half, 0)), 4), round(float(min(mid + half, 1)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    out = ROOT / "results"
    if (out / "bottle_results.json").exists():
        sys.exit("The test set has already been used. Its result stands.")
    full_speed()
    model = Inspector(ROOT / "models")
    warm = Image.open(sorted((a.data / "train" / "good").glob("*.png"))[0])
    for _ in range(3):
        model.raw(warm)  # so the first timing is not a cold start

    rows = []
    for folder in sorted((a.data / "test").iterdir()):
        for path in sorted(folder.glob("*.png")):
            v = model.inspect(Image.open(path))
            row = {"photo": f"{folder.name}/{path.name}", "label": folder.name, "score": v.score,
                   "over_limit": v.ratio, "reject": v.reject, "seconds": v.seconds, "wrong_view": v.wrong_view,
                   "hot_spot_on_defect": None}
            if folder.name != "good":
                mask = Image.open(a.data / "ground_truth" / folder.name / f"{path.stem}_mask.png").convert("L")
                mask = mask.resize((SIZE, SIZE), Image.Resampling.NEAREST).filter(ImageFilter.MaxFilter(17))
                y, x = np.unravel_index(v.heat.argmax(), v.heat.shape)  # within one 8-pixel patch counts
                row["hot_spot_on_defect"] = bool(np.asarray(mask)[y, x] > 0)
            rows.append(row)
    t = pd.DataFrame(rows)
    good, bad = t[t.label == "good"], t[t.label != "good"]
    caught, false = int(bad.reject.sum()), int(good.reject.sum())
    pairs = np.sign(bad.score.to_numpy()[:, None] - good.score.to_numpy()[None])
    result = {
        "good_photos": len(good), "defective_photos": len(bad),
        "caught": caught, "caught_range": interval(caught, len(bad)),
        "false_rejects": false, "false_reject_range": interval(false, len(good)),
        "one_false_reject_is": 1 / len(good),
        "by_defect": {k: {"photos": len(g), "caught": int(g.reject.sum()),
                          "hot_spot_on_defect": int(g.hot_spot_on_defect.sum())} for k, g in bad.groupby("label")},
        "misses": bad.loc[~bad.reject, "photo"].tolist(),
        "false_reject_photos": good.loc[good.reject, "photo"].tolist(),
        "hot_spot_on_defect": int(bad.hot_spot_on_defect.sum()),
        "ranking_auroc": round(float((pairs + 1).mean() / 2), 4),
        "wrong_view_warnings": t.loc[t.wrong_view, "photo"].tolist(),
        "median_seconds": round(float(t.seconds.median()), 4), "slowest_seconds": round(float(t.seconds.max()), 4),
        "timed_on": platform.processor() or platform.machine(),
        "threshold": model.meta["threshold"], "backbone": model.meta["backbone"],
        "model_sha256": hashlib.sha256(b"".join((ROOT / "models" / f).read_bytes() for f in
                                                ("bottle_patchcore.onnx", "bottle_memory.bin"))).hexdigest(),
    }
    t.round(5).to_csv(out / "bottle_scores.csv", index=False)
    (out / "bottle_results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
