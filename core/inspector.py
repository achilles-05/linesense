"""Bottle inspection: the same code is used to set the threshold, run the test and serve the app."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_square(image: Image.Image) -> Image.Image:
    """Upright RGB picture, cropped to its central square."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def preprocess(image: Image.Image) -> np.ndarray:
    """Picture to the 1 x 3 x 256 x 256 array the model expects."""
    small = load_square(image).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    x = (np.asarray(small, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


@dataclass
class Verdict:
    score: float          # how unusual the strangest spot is
    threshold: float      # highest score among the held-back good bottles
    heat: np.ndarray      # 256 x 256 anomaly map
    heat_limit: float     # highest map value seen on held-back good bottles
    typical: float        # median of the map, used to spot photos of something else
    typical_limit: float
    seconds: float

    @property
    def reject(self) -> bool:
        return self.score > self.threshold

    @property
    def ratio(self) -> float:
        return self.score / self.threshold

    @property
    def wrong_view(self) -> bool:
        """True when most of the photo looks unfamiliar, so it is probably not this kind of picture."""
        return self.typical > self.typical_limit


class Inspector:
    def __init__(self, folder: str | Path, threads: int = 0):
        import onnxruntime as ort

        folder = Path(folder)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(folder / "bottle_patchcore.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0].name
        meta = folder / "bottle_meta.json"
        self.meta = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}

    def raw(self, image: Image.Image) -> tuple[float, np.ndarray, float]:
        """Score, anomaly map and seconds taken, before any threshold is applied."""
        start = time.perf_counter()
        score, heat = self.session.run(None, {self.input: preprocess(image)})
        return float(np.ravel(score)[0]), np.squeeze(heat).astype(np.float32), time.perf_counter() - start

    def inspect(self, image: Image.Image) -> Verdict:
        score, heat, seconds = self.raw(image)
        m = self.meta
        return Verdict(score, m["threshold"], heat, m["heat_limit"], float(np.median(heat)),
                       m["typical_limit"], seconds)


def overlay(image: Image.Image, heat: np.ndarray, limit: float, size: int = 640) -> Image.Image:
    """Shade the spots that are stranger than anything on a good bottle.

    Below the limit nothing is drawn, so a clean bottle stays clean.
    """
    base = load_square(image).resize((size, size), Image.Resampling.LANCZOS)
    m = np.asarray(Image.fromarray(heat).resize((size, size), Image.Resampling.BICUBIC))
    strength = np.clip((m - limit) / limit, 0, 1)          # 0 at the limit, 1 at twice the limit
    alpha = np.where(m > limit, 0.35 + 0.45 * strength, 0.0)[..., None]
    low, high = np.array([255, 196, 0.0]), np.array([224, 32, 32.0])
    colour = low + (high - low) * strength[..., None]
    out = np.asarray(base, dtype=np.float32) * (1 - alpha) + colour * alpha
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)))
