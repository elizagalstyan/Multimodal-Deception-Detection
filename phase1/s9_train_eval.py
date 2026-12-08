"""S9 - Train and test the four reference conditions on the ten runs; Phase 1 descriptives.

For each run: au_only, audio_only and early_zero are trained on the whole training half with
their selected hyperparameters and the run's initialisation seed, and predict the test half.
late_fusion = mean of the au_only and audio_only probabilities. A failed training run is
repeated once with the next seed and logged; no run is dropped (the 5x2cv test needs all ten).

Output (S9_results/):
  predictions.csv            run_id, seed, fold, condition, clip_id, speaker_id, label, prob, pred
  metrics_by_run.csv         run x condition: MCC, balanced accuracy, F1, AUC, confusion cells,
                             degenerate flag, fit seconds
  phase1_descriptives.csv    per condition: mean and SD over the ten runs (the Phase 1 result)
  pooled_confusion.csv       confusion matrix per condition pooled over the ten runs
  sensitivity_statement.json smallest detectable mean dMCC (zero-lag early fusion vs late fusion)
  timing.json                fit times and the projected cost of Phase 2
  failures.csv               any repeated training run
  phase1_report.md           human-readable summary of all of the above
  mcc_by_run.png             MCC of every run per condition
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .common import Config, PipelineError, classification_allowed, read_json, require, utc_now, write_json
from .models import (CONDITIONS_TRAINED, TrainingFailure, conditions_for, device_of, fit_predict,
                     load_corpus, prepare, set_threads)
from .s7_splits import load as load_splits, run_speakers
from .stats import describe_runs, diff_matrix, metrics, sensitivity_min_delta

LOG = logging.getLogger("phase1")
LABELS = {"au_only": "AU-only", "audio_only": "Audio-only", "late_fusion": "Late fusion",
          "early_zero": "Zero-lag early fusion"}


def run(cfg: Config) -> pd.DataFrame:
    classification_allowed(cfg)
    set_threads(cfg)
    corpus = load_corpus(cfg)
    hv, runs = load_splits(cfg)
    sel = read_json(require(cfg.step_dir("s8", False) / "selected_params.json", "s8"))
    out = cfg.step_dir("s9")
    mcfg = cfg.get("model", {})
    norm = cfg.get("training.normalisation", "train_global")
    thr = float(cfg.get("evaluation.threshold", 0.5))
    dev = device_of(cfg)
    trained, reported = conditions_for(cfg)
    LOG.info("Conditions: %s", ", ".join(LABELS[c] for c in reported))
    preds, mrows, failures = [], [], []

    for _, r in runs.iterrows():
        rid = int(r["run_id"])
        if str(rid) not in sel or any(c not in sel[str(rid)] for c in trained):
            raise PipelineError(f"Tuning results for run {rid} are incomplete; finish S8 first.")
        tr_spk, te_spk = run_speakers(hv, r)
        trc, tec = corpus.clips_of(tr_spk), corpus.clips_of(te_spk)
        ytr, yte = corpus.labels(trc), corpus.labels(tec)
        seed = int(cfg.get("training.init_seed", 1000)) + rid
        probs, secs = {}, {}
        for cond in trained:
            Xtr, Xte = prepare(corpus, trc, tec, cond, norm)
            try:
                probs[cond], secs[cond] = fit_predict(Xtr, ytr, Xte, sel[str(rid)][cond], mcfg, seed, dev)
            except TrainingFailure as exc:
                failures.append({"run_id": rid, "condition": cond, "error": str(exc), "retry_seed": seed + 1})
                LOG.warning("run %d %s failed (%s); repeating once with seed %d", rid, cond, exc, seed + 1)
                probs[cond], secs[cond] = fit_predict(Xtr, ytr, Xte, sel[str(rid)][cond], mcfg, seed + 1, dev)
        if "late_fusion" in reported:
            probs["late_fusion"] = (probs["au_only"] + probs["audio_only"]) / 2.0
            secs["late_fusion"] = 0.0
        spk = dict(zip(corpus.index["clip_id"], corpus.index["speaker_id"]))
        for cond in reported:
            m = metrics(yte, probs[cond], thr)
            mrows.append({"run_id": rid, "seed": int(r["seed"]), "fold": int(r["fold"]), "condition": cond,
                          **m, "n_test": len(tec), "fit_seconds": round(secs[cond], 2)})
            for cid, y, p in zip(tec, yte, probs[cond]):
                preds.append({"run_id": rid, "seed": int(r["seed"]), "fold": int(r["fold"]), "condition": cond,
                              "clip_id": cid, "speaker_id": spk[cid], "label": int(y), "prob": float(p),
                              "pred": int(p >= thr)})
        LOG.info("run %d | " + " | ".join(f"{LABELS[r_['condition']]} MCC {r_['mcc']:+.3f}"
                                         for r_ in mrows[-len(reported):]), rid)

    pr, mt = pd.DataFrame(preds), pd.DataFrame(mrows)
    pr.to_csv(out / "predictions.csv", index=False)
    mt.to_csv(out / "metrics_by_run.csv", index=False)
    pd.DataFrame(failures, columns=["run_id", "condition", "error", "retry_seed"]).to_csv(out / "failures.csv", index=False)

    desc = describe_runs(mt).reindex(reported)
    desc.to_csv(out / "phase1_descriptives.csv")
    pooled = mt.groupby("condition")[["tp", "fp", "tn", "fn"]].sum().reindex(reported)
    pooled.to_csv(out / "pooled_confusion.csv")

    sens = None
    if len(runs) == 10 and {"early_zero", "late_fusion"} <= set(reported):
        d = diff_matrix(mt, "early_zero", "late_fusion", "mcc")
        sens = sensitivity_min_delta(d, float(cfg.get("evaluation.alpha", 0.05)))
        sens["comparison"] = "early_zero - late_fusion (MCC), used only for its run-to-run variability"
        write_json(sens, out / "sensitivity_statement.json")
    else:
        (out / "sensitivity_statement.json").unlink(missing_ok=True)  # never leave a stale one behind
        LOG.info("Sensitivity statement skipped: it needs zero-lag early fusion and late fusion on ten runs.")

    timing = _timing(cfg, mt)
    write_json(timing, out / "timing.json")
    _plot(mt, out, reported)
    _report(cfg, desc, pooled, sens, timing, failures, out)
    LOG.info("Phase 1 descriptives (mean +/- SD over %d runs):\n%s", len(runs),
             desc[["mcc_mean", "mcc_sd", "balanced_accuracy_mean", "f1_mean", "auc_mean"]].round(3).to_string())
    if sens:
        LOG.info("Sensitivity: the smallest mean dMCC detectable by the combined 5x2cv F test at alpha=%.2f "
                 "is %.3f", sens["alpha"], sens["delta_min"])
    return mt


def _timing(cfg: Config, mt: pd.DataFrame) -> dict:
    tl = cfg.step_dir("s8", False) / "tuning_log.csv"
    k = int(cfg.get("tuning.inner_folds", 3))
    n_cfg = int(cfg.get("tuning.n_configs", 20))
    final = mt[mt["condition"].isin(CONDITIONS_TRAINED)]["fit_seconds"]
    res = {"final_fit_seconds_mean": round(float(final.mean()), 2), "final_fits": int(len(final))}
    if tl.exists():
        t = pd.read_csv(tl)
        per_fit = float(t["fit_seconds_total"].sum() / (len(t) * k)) if len(t) else float("nan")
        res.update({"tuning_fit_seconds_mean": round(per_fit, 2), "tuning_fits": int(len(t) * k),
                    "phase1_total_hours": round((t["fit_seconds_total"].sum() + final.sum()) / 3600, 2)})
        # Phase 2 adds two trained conditions (lag-aware, random-lag) on the same ten runs.
        fits_p2 = 2 * 10 * (n_cfg * k + 1)
        res["phase2_projected_fits_per_corpus"] = fits_p2
        res["phase2_projected_hours_per_corpus"] = round(fits_p2 * per_fit / 3600, 2)
    return res


def _plot(mt: pd.DataFrame, out, conds) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, c in enumerate(conds):
        v = mt.loc[mt["condition"] == c, "mcc"].to_numpy()
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=18, alpha=0.75)
        ax.errorbar(i + 0.25, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", color="black", capsize=4)
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_xticks(range(len(conds)), [LABELS[c] for c in conds])
    ax.set_ylabel("MCC (test half)")
    ax.set_title("Phase 1: MCC per run (dots) and mean ± SD (black)")
    fig.tight_layout()
    fig.savefig(out / "mcc_by_run.png", dpi=150)
    plt.close(fig)


def _report(cfg, desc, pooled, sens, timing, failures, out) -> None:
    L = [f"# Phase 1 results: {cfg.name}", "", f"Generated {utc_now()} from `{cfg.path.name}`.",
         "", "Descriptive only. No hypothesis is tested in Phase 1 (Assignment 8, Section 5).", "",
         f"Conditions in this run: {', '.join(LABELS[c] for c in desc.index)}."
         + ("" if len(desc.index) == 4 else " This is a SUBSET of the four Phase 1 reference conditions."), "",
         "## Reference conditions (mean ± SD over the ten speaker-grouped runs)", "",
         "| Condition | MCC | Balanced accuracy | F1 (lie) | AUC | Degenerate runs |",
         "|---|---|---|---|---|---|"]
    for c, r in desc.iterrows():
        L.append(f"| {LABELS[c]} | {r.mcc_mean:.3f} ± {r.mcc_sd:.3f} | {r.balanced_accuracy_mean:.3f} ± "
                 f"{r.balanced_accuracy_sd:.3f} | {r.f1_mean:.3f} ± {r.f1_sd:.3f} | {r.auc_mean:.3f} ± "
                 f"{r.auc_sd:.3f} | {int(r.n_degenerate_runs)} |")
    L += ["", "A degenerate run predicted a single class for every test clip; its MCC is set to 0.", "",
          "## Pooled confusion matrices (sum over runs; lie = positive)", "",
          "| Condition | TP | FP | TN | FN |", "|---|---|---|---|---|"]
    for c, r in pooled.iterrows():
        L.append(f"| {LABELS[c]} | {r.tp} | {r.fp} | {r.tn} | {r.fn} |")
    if sens:
        L += ["", "## Sensitivity statement", "",
              f"Using the run-to-run variability of the MCC difference between zero-lag early fusion and late "
              f"fusion, the smallest mean ΔMCC that would reach significance in the combined 5×2cv F test at "
              f"α = {sens['alpha']} is **{sens['delta_min']:.3f}** (F crit(10, 5) = {sens['f_crit']:.2f}). "
              "A Phase 2 null result can rule out effects of about this size or larger, not smaller ones."]
    L += ["", "## Timing (pilot timing for the compute budget)", ""] + [f"- {k}: {v}" for k, v in timing.items()]
    L += ["", f"Training runs repeated after a failure: {len(failures)}."]
    (out / "phase1_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
