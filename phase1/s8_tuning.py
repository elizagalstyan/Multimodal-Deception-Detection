"""S8 - Hyperparameter tuning of the trained reference conditions by random search.

For every run (training half only) and every trained condition (au_only, audio_only,
early_zero), each of the `n_configs` candidate configurations (20, provisional) is scored by
inner speaker-grouped 3-fold validation inside the training half. The configuration with the
highest mean inner MCC (ties broken by mean inner AUC) is selected. The candidates, the inner
folds and the initialisation seed are identical for every condition. Late fusion is not tuned:
it averages the two tuned unimodal models.

Output (S8_tuning/):
  candidates.json        the shared candidate configurations
  partial/run<r>_<cond>.json   one file per (run, condition); lets an interrupted run resume
  tuning_log.csv         run, condition, config, inner MCC per fold, mean, AUC, fit seconds
  selected_params.json   {run_id: {condition: params}}
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .common import Config, classification_allowed, read_json, write_json
from .models import (TrainingFailure, conditions_for, device_of, fit_predict, load_corpus,
                     prepare, receptive_field, sample_configs, set_threads)
from .s7_splits import load as load_splits, run_speakers
from .stats import metrics

LOG = logging.getLogger("phase1")


def inner_folds(speakers: list[str], k: int, seed: int) -> list[list[str]]:
    sp = sorted(speakers)
    perm = np.random.default_rng(seed).permutation(len(sp))
    return [[sp[i] for i in perm[j::k]] for j in range(k)]


def run(cfg: Config, only_run: int | None = None) -> dict:
    classification_allowed(cfg)
    set_threads(cfg)
    corpus = load_corpus(cfg)
    hv, runs = load_splits(cfg)
    out = cfg.step_dir("s8")
    part = out / "partial"
    part.mkdir(exist_ok=True)
    cands = sample_configs(cfg)
    write_json(cands, out / "candidates.json")
    mcfg = cfg.get("model", {})
    k_inner = int(cfg.get("tuning.inner_folds", 3))
    norm = cfg.get("training.normalisation", "train_global")
    dev = device_of(cfg)
    trained, _ = conditions_for(cfg)
    LOG.info("Tuning %d candidates x %d inner folds x %d conditions x %d runs on %s; receptive field %d frames",
             len(cands), k_inner, len(trained), len(runs), dev,
             receptive_field(int(mcfg.get("kernel_size", 5)), mcfg.get("dilations", [1, 2, 4])))

    for _, r in runs.iterrows():
        rid = int(r["run_id"])
        if only_run is not None and rid != only_run:
            continue
        train_spk, _ = run_speakers(hv, r)
        folds = inner_folds(train_spk, k_inner, int(cfg.get("tuning.inner_seed", 100)) + rid)
        init_seed = int(cfg.get("training.init_seed", 1000)) + rid
        for cond in trained:
            pf = part / f"run{rid}_{cond}.json"
            if pf.exists():
                continue
            # Inputs per inner fold are prepared once and reused for every candidate.
            fold_data = []
            for j in range(k_inner):
                val_spk = folds[j]
                tr_spk = [s for s in train_spk if s not in set(val_spk)]
                trc, vac = corpus.clips_of(tr_spk), corpus.clips_of(val_spk)
                Xtr, Xva = prepare(corpus, trc, vac, cond, norm)
                fold_data.append((Xtr, corpus.labels(trc), Xva, corpus.labels(vac)))
            rows = []
            for c in cands:
                mccs, aucs, secs = [], [], 0.0
                for Xtr, ytr, Xva, yva in fold_data:
                    try:
                        p, s = fit_predict(Xtr, ytr, Xva, c, mcfg, init_seed, dev)
                    except TrainingFailure:
                        p, s = fit_predict(Xtr, ytr, Xva, c, mcfg, init_seed + 1, dev)  # one retry, logged
                        LOG.warning("run %d %s config %d: training failed once; repeated with seed+1",
                                    rid, cond, c["config_id"])
                    m = metrics(yva, p, float(cfg.get("evaluation.threshold", 0.5)))
                    mccs.append(m["mcc"])
                    aucs.append(m["auc"])
                    secs += s
                rows.append({"run_id": rid, "condition": cond, **c,
                             **{f"inner_mcc_{j + 1}": v for j, v in enumerate(mccs)},
                             "inner_mcc_mean": float(np.mean(mccs)), "inner_auc_mean": float(np.nanmean(aucs)),
                             "fit_seconds_total": round(secs, 2)})
            best = max(rows, key=lambda x: (x["inner_mcc_mean"], x["inner_auc_mean"]))
            write_json({"rows": rows, "selected": {k: best[k] for k in cands[0]}}, pf)
            LOG.info("run %d | %-10s | best config %d | inner MCC %.3f", rid, cond, best["config_id"],
                     best["inner_mcc_mean"])

    # Collect everything that exists so far.
    allrows, selected = [], {}
    for pf in sorted(part.glob("run*_*.json")):
        d = read_json(pf)
        allrows += d["rows"]
        rid, cond = pf.stem[3:].split("_", 1)
        selected.setdefault(str(int(rid)), {})[cond] = d["selected"]
    pd.DataFrame(allrows).to_csv(out / "tuning_log.csv", index=False)
    write_json(selected, out / "selected_params.json")
    n_done = sum(len(v) for v in selected.values())
    LOG.info("Tuning complete for %d of %d (run, condition) pairs.", n_done, len(runs) * len(trained))
    return selected
