"""Unit tests for the statistical procedures. Run:  python -m pytest -q tests"""
import numpy as np
import pandas as pd
from scipy import stats as sps

from phase1.models import build_input, Corpus, receptive_field
from phase1.s7_splits import make_halvings, runs_table
from phase1.s5_egemaps import to_video_grid
from phase1.stats import combined_5x2cv_f, metrics, sensitivity_min_delta, speaker_bootstrap_delta


def test_combined_f_matches_formula():
    rng = np.random.default_rng(0)
    d = rng.normal(0.05, 0.03, (5, 2))
    s2 = ((d - d.mean(1, keepdims=True)) ** 2).sum(1)
    f = (d ** 2).sum() / (2 * s2.sum())
    r = combined_5x2cv_f(d)
    assert np.isclose(r["f"], f)
    assert np.isclose(r["p"], sps.f.sf(f, 10, 5))


def test_sensitivity_delta_hits_critical_value():
    rng = np.random.default_rng(1)
    d = rng.normal(0.02, 0.05, (5, 2))
    s = sensitivity_min_delta(d, 0.05)
    shifted = d - d.mean() + s["delta_min"]
    assert np.isclose(combined_5x2cv_f(shifted)["f"], s["f_crit"], rtol=1e-6)
    # a slightly larger effect is significant, a slightly smaller one is not
    assert combined_5x2cv_f(shifted + 1e-3)["p"] < 0.05 < combined_5x2cv_f(shifted - 1e-3)["p"]


def test_metrics_degenerate_and_perfect():
    y = np.array([0, 0, 1, 1])
    assert metrics(y, [0.9, 0.9, 0.9, 0.9])["degenerate"] and metrics(y, [0.9] * 4)["mcc"] == 0.0
    m = metrics(y, [0.1, 0.2, 0.8, 0.9])
    assert m["mcc"] == 1.0 and m["auc"] == 1.0 and m["tp"] == 2


def test_halvings_have_no_leakage_and_are_reproducible():
    spk = [f"s{i}" for i in range(80)]
    h1, h2 = make_halvings(spk, [1, 2, 3, 4, 5]), make_halvings(spk, [1, 2, 3, 4, 5])
    assert h1 == h2
    for v in h1.values():
        assert not set(v["A"]) & set(v["B"]) and len(v["A"]) == len(v["B"]) == 40
    assert len(runs_table(h1)) == 10


def test_bootstrap_zero_when_conditions_identical():
    rows = []
    rng = np.random.default_rng(2)
    for r in range(10):
        for k in range(20):
            p = rng.random()
            for c in ("a", "b"):
                rows.append({"run_id": r, "condition": c, "clip_id": f"{r}_{k}", "speaker_id": f"sp{k // 4}",
                             "label": k % 2, "prob": p})
    res = speaker_bootstrap_delta(pd.DataFrame(rows), "a", "b", n_boot=50)
    assert res["mean_delta"] == 0 and res["ci_low"] == 0 and res["ci_high"] == 0


def test_shift_keeps_length_and_direction():
    T, k = 100, 15
    au = np.arange(T, dtype=float)[:, None]
    lld = np.arange(T, dtype=float)[:, None] + 1000
    c = Corpus(pd.DataFrame({"clip_id": ["x"], "speaker_id": ["s"], "label": [1]}), {"x": au}, {"x": lld}, k)
    x0, x5 = build_input(c, "x", "early_zero", 0), build_input(c, "x", "early_zero", 5)
    assert x0.shape == x5.shape == (T - 2 * k, 2)
    assert x5[0, 1] - 1000 == x5[0, 0] + 5     # voice frame t+5 is paired with face frame t


def test_video_grid_masks_unvoiced_f0():
    F0 = "F0semitoneFrom27.5Hz_sma3nz"
    lld = pd.DataFrame({"start_s": np.arange(9) * 0.01, "end_s": np.arange(9) * 0.01 + 0.02,
                        "Loudness_sma3": 1.0, F0: [0, 0, 0, 0, 30, 30, 0, 0, 0]})
    g = to_video_grid(lld, 30, 3, [F0])
    assert np.isnan(g.loc[0, F0]) and g.loc[1, F0] == 30 and np.isnan(g.loc[2, F0])
    assert np.isclose(g.loc[1, "voiced_fraction"], 2 / 3)


def test_receptive_field_default_is_about_one_second():
    assert receptive_field(5, (1, 2, 4)) == 29
