"""Train PatchCore on good bottles and set the reject threshold on held-back good bottles.

Never opens the test folder.

    python training/1_train_bottle.py --data path/to/bottle --backbone resnet18 --coreset 0.05 --out models
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.fullspeed import full_speed  # noqa: E402

full_speed()  # before the heavy imports, which are slow in battery-saving mode

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import torch  # noqa: E402
from anomalib.models.components.sampling.k_center_greedy import KCenterGreedy  # noqa: E402
from anomalib.models.image.patchcore.torch_model import PatchcoreModel  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402
from onnx.external_data_helper import set_external_data  # noqa: E402
from PIL import Image  # noqa: E402

from core.inspector import Inspector, preprocess  # noqa: E402

SPLIT_SEED = 2026
HOLD_BACK = 40
MEMORY_FILE = "bottle_memory.bin"


def quick_distances(self, cluster_center) -> None:
    """Same distances as anomalib's own step, from one matrix product instead of copying every patch.

    About ten times faster on a laptop CPU. tests/test_core.py checks that it picks the same patches.
    """
    if cluster_center is None:
        return
    if self.min_distances is None:
        self.square = self.features.pow(2).sum(1)
    centre = self.features[cluster_center].squeeze()
    d = (self.square + centre.dot(centre) - 2 * (self.features @ centre)).clamp_min_(0).sqrt_().unsqueeze(1)
    self.min_distances = d if self.min_distances is None else torch.minimum(self.min_distances, d)


class Exportable(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out.pred_score, out.anomaly_map


def forget_paths(model) -> None:
    """Drop the exporter's notes, which hold the folder paths of whoever trained the model."""
    g = model.graph
    for item in [model, g, *g.node, *g.input, *g.output, *g.value_info, *g.initializer, *model.functions,
                 *(node for f in model.functions for node in f.node)]:
        del item.metadata_props[:]
        item.doc_string = ""


def store_as_half(path: Path) -> None:
    """Keep big weights as 16-bit on disk and turn them back into 32-bit when loaded. Halves the size.

    The memory of good patches goes into its own file next to the model, which keeps each file under 10 MB.
    """
    model = onnx.load(str(path))
    graph, casts = model.graph, []
    for tensor in list(graph.initializer):
        if tensor.data_type != TensorProto.FLOAT:
            continue
        values = numpy_helper.to_array(tensor)
        if values.size < 1024 or np.abs(values).max() > 6e4:
            continue
        half = numpy_helper.from_array(values.astype(np.float16), tensor.name + "_half")
        graph.initializer.remove(tensor)
        graph.initializer.append(half)
        casts.append(helper.make_node("Cast", [half.name], [tensor.name], to=TensorProto.FLOAT))
    for node in reversed(casts):
        graph.node.insert(0, node)
    forget_paths(model)
    memory = path.with_name(MEMORY_FILE)
    memory.unlink(missing_ok=True)  # the writer would add to an old file
    for tensor in graph.initializer:
        if "memory_bank" in tensor.name:
            set_external_data(tensor, location=memory.name)
    onnx.save(model, str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="the MVTec 'bottle' folder")
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--coreset", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SPLIT_SEED)
    np.random.seed(SPLIT_SEED)
    KCenterGreedy.update_distances = quick_distances

    files = sorted((a.data / "train" / "good").glob("*.png"))
    order = np.random.default_rng(SPLIT_SEED).permutation(len(files))
    held = sorted(files[i] for i in order[:HOLD_BACK])
    fit = sorted(files[i] for i in order[HOLD_BACK:])
    print(f"{len(files)} good bottles: {len(fit)} to learn from, {len(held)} held back", flush=True)

    start = time.perf_counter()
    model = PatchcoreModel(layers=["layer2", "layer3"], backbone=a.backbone, pre_trained=True, num_neighbors=9)
    model.train()
    model.feature_extractor.eval()
    with torch.no_grad():
        for i in range(0, len(fit), 8):
            batch = np.concatenate([preprocess(Image.open(f)) for f in fit[i:i + 8]])
            model(torch.from_numpy(batch))
    patches = sum(e.shape[0] for e in model.embedding_store)
    model.subsample_embedding(a.coreset)
    model.eval()
    seconds = time.perf_counter() - start
    print(f"memory bank: {tuple(model.memory_bank.shape)} of {patches} patches, {seconds:.0f}s", flush=True)

    target = a.out / "bottle_patchcore.onnx"
    sample = torch.from_numpy(preprocess(Image.open(held[0])))
    torch.onnx.export(Exportable(model).eval(), (sample,), str(target), input_names=["image"],
                      output_names=["score", "heat"], dynamo=True, external_data=False, verbose=False)
    store_as_half(target)

    # The saved file must agree with the original model before it is trusted.
    inspector = Inspector(a.out)
    gaps = []
    for f in held[:8]:
        with torch.no_grad():
            want = model(torch.from_numpy(preprocess(Image.open(f))))
        score, heat, _ = inspector.raw(Image.open(f))
        gaps.append(abs(score - want.pred_score.item()) / want.pred_score.item())
        gaps.append(float(np.abs(heat - want.anomaly_map.numpy().squeeze()).max() / heat.max()))
    print(f"largest gap between saved file and original model: {max(gaps):.4%}", flush=True)
    assert max(gaps) < 0.01, "exported model disagrees with the original"

    # Threshold rule, fixed before the test set is opened:
    # reject a bottle that looks stranger than every held-back good bottle.
    results = [inspector.raw(Image.open(f)) for f in held]
    scores = np.array([r[0] for r in results])
    medians = np.array([np.median(r[1]) for r in results])
    meta = {
        "backbone": a.backbone, "layers": ["layer2", "layer3"], "coreset": a.coreset,
        "memory_patches": int(model.memory_bank.shape[0]), "all_patches": int(patches),
        "fit_images": len(fit), "held_back_images": len(held), "split_seed": SPLIT_SEED,
        "threshold_rule": "highest score among the held-back good bottles",
        "threshold": float(scores.max()),
        "heat_limit": float(max(r[1].max() for r in results)),
        # For the "wrong kind of photo" warning only. Half-smashed fake bottles stay below this and
        # photos of unrelated things land above it. It plays no part in pass or reject.
        "typical_limit": float(medians.max() * 2.5),
        "held_back_scores": [round(float(s), 4) for s in scores],
        "held_back_medians": [round(float(m), 4) for m in medians],
        "held_back_files": [f.name for f in held],
        "train_seconds": round(seconds, 1),
        "file_mb": round((target.stat().st_size + target.with_name(MEMORY_FILE).stat().st_size) / 1e6, 1),
    }
    (a.out / "bottle_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"held-back scores {scores.min():.2f} to {scores.max():.2f}, threshold {meta['threshold']:.2f}, "
          f"file {meta['file_mb']} MB", flush=True)


if __name__ == "__main__":
    main()
