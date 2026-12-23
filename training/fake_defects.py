"""Paint fake chips, dirt and cracks on held-back good bottles, to compare model sizes without the test set.

    python training/fake_defects.py --data path/to/bottle --models folder_a folder_b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.fullspeed import full_speed  # noqa: E402
from core.inspector import Inspector  # noqa: E402


def paint(image: Image.Image, kind: str, rng) -> Image.Image:
    """One fake defect of a random size, place and shade. The bottle mouth is centred in the photo."""
    w = image.width
    angle = rng.uniform(0, 2 * np.pi)
    radius = {"chip": rng.uniform(0.33, 0.42), "dirt": rng.uniform(0.0, 0.36), "crack": rng.uniform(0.27, 0.38)}[kind] * w
    x, y = w / 2 + radius * np.cos(angle), w / 2 + radius * np.sin(angle)
    layer = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(layer)
    if kind == "crack":
        points, heading = [(x, y)], rng.uniform(0, 2 * np.pi)
        for _ in range(6):
            heading += rng.normal(0, 0.45)
            step = rng.uniform(0.012, 0.03) * w
            points.append((points[-1][0] + step * np.cos(heading), points[-1][1] + step * np.sin(heading)))
        draw.line(points, fill=255, width=int(rng.integers(2, 6)))
        shade, strength, blur = rng.uniform(150, 230), rng.uniform(0.6, 0.95), 0.8
    else:
        size = rng.uniform(0.02, 0.06) * w
        turn = np.sort(rng.uniform(0, 2 * np.pi, 11))
        reach = size * rng.uniform(0.5, 1.3, 11)
        draw.polygon([(x + r * np.cos(t), y + r * np.sin(t)) for r, t in zip(reach, turn)], fill=255)
        shade = rng.uniform(170, 245) if kind == "chip" else rng.uniform(70, 160)
        strength, blur = rng.uniform(0.6, 0.95), 2.0 if kind == "chip" else 3.5
    mask = np.asarray(layer.filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32)[..., None] / 255 * strength
    tint = np.array([1.0, 1.0, 1.0]) if kind != "dirt" else np.array([1.0, 0.88, 0.7])
    grain = rng.normal(0, 8, (*image.size[::-1], 1))
    out = np.asarray(image, dtype=np.float32) * (1 - mask) + (shade * tint + grain) * mask
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    a = ap.parse_args()
    full_speed()
    report = {}
    for folder in a.models:
        model = Inspector(folder)
        meta, rng = model.meta, np.random.default_rng(5)
        rows, seconds = {"chip": [], "dirt": [], "crack": []}, []
        for name in meta["held_back_files"]:
            image = Image.open(a.data / "train" / "good" / name).convert("RGB")
            for kind in rows:
                score, _, took = model.raw(paint(image, kind, rng))
                rows[kind].append(score / meta["threshold"])
                seconds.append(took)
        allr = np.concatenate(list(rows.values()))
        report[meta["backbone"]] = {
            "file_mb": meta["file_mb"], "seconds_per_photo": round(float(np.median(seconds)), 3),
            "caught": {k: f"{int((np.array(v) > 1).sum())} of {len(v)}" for k, v in rows.items()},
            "caught_all": round(float((allr > 1).mean()), 4),
            "median_score_over_limit": round(float(np.median(allr)), 3),
        }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
