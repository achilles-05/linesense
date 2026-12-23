"""The two shortcuts in the bottle training must not change any answer. Needs anomalib and onnx."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
torch = pytest.importorskip("torch")
centers = pytest.importorskip("anomalib.models.components.sampling.k_center_greedy")


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("train_bottle", ROOT / "training" / "1_train_bottle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quick_distances_picks_the_same_patches(script, monkeypatch):
    torch.manual_seed(0)
    groups = torch.randn(40, 128)
    patches = groups[torch.randint(40, (6000,))] + 0.35 * torch.randn(6000, 128)

    def picks():
        torch.manual_seed(1)
        sampler = centers.KCenterGreedy(embedding=patches, sampling_ratio=0.04)
        sampler.model.random_state = 1
        return sampler.select_coreset_idxs()

    own = picks()
    monkeypatch.setattr(centers.KCenterGreedy, "update_distances", script.quick_distances)
    assert picks() == own


def test_saved_model_keeps_its_memory_in_a_second_file(script, tmp_path):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    bank = np.random.default_rng(0).normal(size=(64, 32)).astype(np.float16).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["image", "model.memory_bank"], ["score"])], "small",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info("score", TensorProto.FLOAT, [1, 32])],
        [numpy_helper.from_array(bank, "model.memory_bank")])
    path = tmp_path / "bottle_patchcore.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), str(path))
    for _ in range(2):  # saving twice must not grow the second file
        script.store_as_half(path)
        assert (tmp_path / script.MEMORY_FILE).stat().st_size == bank.size * 2
    image = np.ones((1, 64), np.float32)
    score = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": image})[0]
    assert np.allclose(score, image @ bank, atol=1e-4)
