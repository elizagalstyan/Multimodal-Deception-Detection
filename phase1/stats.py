"""Metrics and statistical procedures of the protocol (A8, Section 5).

Phase 1 uses: metrics(), describe_runs(), sensitivity_min_delta().
Phase 2 will reuse: combined_5x2cv_f() and speaker_bootstrap_delta(), which are implemented and
unit-tested here (tests/test_stats.py) so that the confirmatory analysis code is fixed before
any lag condition is run (Gate A).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score)


def metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """MCC (primary), balanced accuracy, F1 (lie = positive class) and AUC, plus the confusion
    cells. MCC is defined as 0 when a model predicts a single class (sklearn's convention); such
    runs are flagged as `degenerate` so that they are visible in the report."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "mcc": float(matthews_corrcoef(y_true, pred)) if len(np.unique(pred)) > 1 else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, pos_label=1, zero_division=0)),
        "auc": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "degenerate": bool(len(np.unique(pred)) == 1),
    }
    return out


def describe_runs(m: pd.DataFrame, metric_cols=("mcc", "balanced_accuracy", "f1", "auc")) -> pd.DataFrame:
    """Mean and SD over the ten run-level estimates, per condition (Phase 1 descriptives)."""
    g = m.groupby("condition")[list(metric_cols)]
    res = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    res["n_runs"] = m.groupby("condition").size()
    res["n_degenerate_runs"] = m.groupby("condition")["degenerate"].sum()
    return res


def diff_matrix(m: pd.DataFrame, cond_a: str, cond_b: str, metric: str = "mcc") -> np.ndarray:
    """5 x 2 array of run-wise differences (a - b), rows = halvings (seed), cols = folds."""
    a = m[m["condition"] == cond_a].set_index(["seed", "fold"])[metric]
    b = m[m["condition"] == cond_b].set_index(["seed", "fold"])[metric]
    d = (a - b).unstack("fold").sort_index()
    if d.shape != (5, 2) or d.isna().any().any():
        raise ValueError(f"Need all 10 runs for {cond_a} and {cond_b}; got shape {d.shape}")
    return d.to_numpy()


def combined_5x2cv_f(diffs: np.ndarray) -> dict:
    """Alpaydin's (1999) combined 5x2cv F test.

    diffs[i, j] = difference in the metric on fold j of replication i.
    f = sum_ij diffs^2 / (2 * sum_i s_i^2),  s_i^2 = sum_j (diffs[i, j] - mean_i)^2,
    approximately F(10, 5) under H0 (equal performance).
    """
    d = np.asarray(diffs, dtype=float)
    if d.shape != (5, 2):
        raise ValueError("diffs must be 5 x 2")
    s2 = ((d - d.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    denom = 2.0 * s2.sum()
    if denom <= 0:
        return {"f": float("inf") if (d ** 2).sum() > 0 else float("nan"), "p": 0.0 if (d ** 2).sum() > 0 else 1.0,
                "mean_diff": float(d.mean()), "df": (10, 5)}
    f = float((d ** 2).sum() / denom)
    return {"f": f, "p": float(sps.f.sf(f, 10, 5)), "mean_diff": float(d.mean()), "df": (10, 5)}


def sensitivity_min_delta(diffs: np.ndarray, alpha: float = 0.05) -> dict:
    """Smallest mean difference that would reach significance in the combined 5x2cv F test,
    given the run-to-run variability observed in `diffs` (A8, Section 2).

    The observed differences are centred (e = d - mean(d)) to keep their variability but remove
    their mean, and a constant delta is added. Adding a constant leaves every s_i^2 unchanged,
    and because sum(e) = 0 the test statistic becomes (sum e^2 + 10 delta^2) / (2 sum s_i^2).
    Setting it equal to the critical value F_(1-alpha)(10, 5) and solving gives
        delta_min = sqrt(max(0, 2 * F_crit * sum s_i^2 - sum e^2) / 10).
    """
    d = np.asarray(diffs, dtype=float)
    e = d - d.mean()
    s2 = ((d - d.mean(axis=1, keepdims=True)) ** 2).sum()
    fcrit = float(sps.f.ppf(1 - alpha, 10, 5))
    val = 2 * fcrit * s2 - (e ** 2).sum()
    return {"delta_min": float(np.sqrt(max(0.0, val) / 10.0)), "f_crit": fcrit,
            "sum_s2": float(s2), "observed_mean_diff": float(d.mean()), "alpha": alpha}


def speaker_bootstrap_delta(pred: pd.DataFrame, cond_a: str, cond_b: str, n_boot: int = 2000,
                            seed: int = 1, threshold: float = 0.5) -> dict:
    """95% speaker-level bootstrap interval for the mean (over runs) MCC difference a - b.

    In each resample, the test speakers of every run are drawn with replacement (all clips of a
    drawn speaker enter), MCC is recomputed for both conditions on the same resampled clips,
    and the ten run differences are averaged.
    `pred` needs columns run_id, condition, clip_id, speaker_id, label, prob.
    """
    rng = np.random.default_rng(seed)
    runs = sorted(pred["run_id"].unique())
    prepared = []
    for r in runs:
        p = pred[pred["run_id"] == r]
        a = p[p["condition"] == cond_a].set_index("clip_id")
        b = p[p["condition"] == cond_b].set_index("clip_id").loc[a.index]
        spk = a["speaker_id"].to_numpy()
        groups = {s: np.flatnonzero(spk == s) for s in np.unique(spk)}
        prepared.append((a["label"].to_numpy().astype(int), (a["prob"].to_numpy() >= threshold).astype(int),
                         (b["prob"].to_numpy() >= threshold).astype(int), groups))

    def mcc(y, yhat):
        return matthews_corrcoef(y, yhat) if len(np.unique(yhat)) > 1 and len(np.unique(y)) > 1 else 0.0

    point = np.mean([mcc(y, pa) - mcc(y, pb) for y, pa, pb, _ in prepared])
    boots = np.empty(n_boot)
    for k in range(n_boot):
        ds = []
        for y, pa, pb, groups in prepared:
            keys = list(groups)
            draw = rng.choice(len(keys), size=len(keys), replace=True)
            ii = np.concatenate([groups[keys[j]] for j in draw])
            ds.append(mcc(y[ii], pa[ii]) - mcc(y[ii], pb[ii]))
        boots[k] = np.mean(ds)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean_delta": float(point), "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot}
