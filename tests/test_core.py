"""Checks on the parts that would be easy to get quietly wrong. Run with: python -m pytest tests -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import metrics  # noqa: E402
from core.config import BASELINE_MIN, BUFFERS, FAULT_KEYS, NAMES  # noqa: E402
from core.features import compare  # noqa: E402
from core.sim import simulate  # noqa: E402


@pytest.fixture(scope="module")
def shift():
    return simulate(42, 420, "packer_jam", 0.8, 200)


def test_every_minute_is_accounted_for(shift):
    for m in NAMES:
        parts = shift.log[[f"{m}_run", f"{m}_stop", f"{m}_starved", f"{m}_blocked"]]
        assert parts.min().min() >= -1e-9
        assert np.allclose(parts.sum(axis=1), 1, atol=1e-6)


def test_no_cans_appear_or_vanish(shift):
    """Cans can only sit in a buffer or inside a machine, so each step lags the one before by a known amount."""
    made = [shift.log[f"{m}_cans"].cumsum().to_numpy() for m in NAMES]
    start = shift.log[[f"buffer_{j + 1}" for j in range(4)]].iloc[0].to_numpy() / 100
    for j, (_, size) in enumerate(BUFFERS):
        held = made[j] - made[j + 1] + start[j] * size
        assert held.min() >= -900 and held.max() <= size + 900  # a lot or two in transit on either side


def test_buffers_stay_within_limits(shift):
    levels = shift.log[[f"buffer_{j + 1}" for j in range(4)]].to_numpy()
    assert levels.min() >= 0 and levels.max() <= 100


def test_oee_is_the_product_and_matches_good_output(shift):
    part = shift.log.iloc[200:260]
    m = metrics.oee(part)
    assert m["oee"] == pytest.approx(m["availability"] * m["performance"] * m["quality"])
    good = part["Printing_cans"].sum() * m["quality"]
    assert m["oee"] == pytest.approx(good / (60 * 2100))
    rolling = metrics.oee_over_time(shift.log).set_index("minute")["oee"]
    assert rolling[259] == pytest.approx(m["oee"])


def test_pareto_adds_up(shift):
    p = metrics.pareto(shift.stops, 0, 420)
    assert p["share"].sum() == pytest.approx(100)
    assert p["running"].iloc[-1] == pytest.approx(100)
    stopped = sum(shift.log[f"{m}_stop"].sum() for m in NAMES)
    no_metal = shift.stops.query("kind == 'no material'")["minutes"].sum()
    assert p["minutes"].sum() == pytest.approx(stopped + no_metal, rel=0.01)


def test_same_seed_gives_same_shift():
    a, b = simulate(9, 200, "misprint", 0.5, 140), simulate(9, 200, "misprint", 0.5, 140)
    pd.testing.assert_frame_equal(a.log, b.log)


def test_baseline_never_contains_the_fault():
    """With the same seed, the two-hour baseline differs only through random draws, never through the fault's own signal."""
    for fault, column in (("cold_washer", "bath_c"), ("low_air", "air_bar")):
        run = simulate(5, 300, fault, 1.0, BASELINE_MIN)
        early, late = run.log[column].iloc[:BASELINE_MIN - 5].median(), run.log[column].iloc[-60:].median()
        assert early - late > 0.8


def test_comparison_only_looks_backwards():
    run = simulate(3, 420, "misprint", 0.9, 300)
    whole, cut = compare(run.log, 290), compare(run.log.iloc[:290])
    pd.testing.assert_frame_equal(whole, cut)
    assert not compare(run.log, 290)["change"].isna().any()


@pytest.mark.skipif(not (ROOT / "models" / "diagnosis.joblib").exists(), reason="model not trained yet")
def test_evidence_adds_up_to_the_answer():
    from core.diagnosis import Diagnoser, contributions

    model = Diagnoser(ROOT / "models")
    x = compare(simulate(12, 300, "low_air", 0.7, 180).log)["change"].to_numpy(dtype=np.float32)
    forest = model.cause_model
    start = np.mean([e.tree_.value[0, 0] / e.tree_.value[0, 0].sum() for e in forest.estimators_], axis=0)
    assert np.allclose(start + contributions(forest, x).sum(axis=0), forest.predict_proba(x[None])[0], atol=1e-6)


@pytest.mark.skipif(not list((ROOT / "results").glob("blind_round_*/answers.csv")), reason="blind test not run yet")
def test_blind_shifts_were_never_trained_on():
    for path in (ROOT / "results").glob("blind_round_*/answers.csv"):
        t = pd.read_csv(path)
        assert t["seed"].min() >= 10_000_000 and t["seed"].is_unique
        counts = t.loc[t["fault"] != "healthy", "fault"].value_counts()
        assert counts.sum() == 100 and set(counts.index) == set(FAULT_KEYS) and counts.min() >= 12


@pytest.mark.skipif(not (ROOT / "results" / "bottle_results.json").exists(), reason="bottle test not run yet")
def test_bottle_summary_matches_the_photo_list():
    r = json.loads((ROOT / "results" / "bottle_results.json").read_text(encoding="utf-8"))
    t = pd.read_csv(ROOT / "results" / "bottle_scores.csv")
    bad = t[t.label != "good"]
    assert len(t) == 83 and len(bad) == 63
    assert r["caught"] == int(bad.reject.sum()) and r["false_rejects"] == int(t[t.label == "good"].reject.sum())
    assert len(r["misses"]) == 63 - r["caught"]
