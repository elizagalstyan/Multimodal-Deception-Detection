"""S7 - Five seeded speaker-grouped halvings (seeds 1-5) -> ten train/test runs (5x2cv).

For each seed, the retained speakers are shuffled and cut into two halves A and B of (almost)
equal size. Each halving gives two runs: train on A / test on B (fold 1) and the reverse
(fold 2). No speaker ever appears in both the training and the test half of a run. The same
ten runs are used by every condition in Phase 1 and Phase 2.

Output (S7_splits/):
  splits.json         {seed: {"A": [speaker ids], "B": [speaker ids]}}
  runs.csv            run_id, seed, fold, train_half, test_half
  split_balance.csv   per run: training/test speakers, clips, lies, truths
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .common import Config, PipelineError, classification_allowed, require, write_json

LOG = logging.getLogger("phase1")


def make_halvings(speakers: list[str], seeds: list[int]) -> dict:
    speakers = sorted(speakers)
    out = {}
    for s in seeds:
        perm = np.random.default_rng(s).permutation(len(speakers))
        half = len(speakers) // 2
        out[int(s)] = {"A": sorted(speakers[i] for i in perm[:half]),
                       "B": sorted(speakers[i] for i in perm[half:])}
    return out


def runs_table(halvings: dict) -> pd.DataFrame:
    rows, rid = [], 0
    for seed in sorted(halvings):
        for fold, (tr, te) in enumerate((("A", "B"), ("B", "A")), start=1):
            rows.append({"run_id": rid, "seed": seed, "fold": fold, "train_half": tr, "test_half": te})
            rid += 1
    return pd.DataFrame(rows)


def run_speakers(halvings: dict, run_row) -> tuple[list[str], list[str]]:
    h = halvings[int(run_row["seed"])] if int(run_row["seed"]) in halvings else halvings[str(run_row["seed"])]
    return h[run_row["train_half"]], h[run_row["test_half"]]


def load(cfg: Config) -> tuple[dict, pd.DataFrame]:
    from .common import read_json
    d = cfg.step_dir("s7", False)
    hv = read_json(require(d / "splits.json", "s7"))
    hv = {int(k): v for k, v in hv.items()}
    return hv, pd.read_csv(d / "runs.csv")


def run(cfg: Config) -> pd.DataFrame:
    classification_allowed(cfg)
    idx = pd.read_csv(require(cfg.step_dir("s6b", False) / "feature_index.csv", "s6b"), dtype={"speaker_id": str})
    seeds = [int(s) for s in cfg.get("evaluation.split_seeds", [1, 2, 3, 4, 5])]
    speakers = idx["speaker_id"].unique().tolist()
    k_inner = int(cfg.get("tuning.inner_folds", 3))
    need = 2 * k_inner         # each training half must hold at least one speaker per inner fold
    if len(speakers) < need:
        raise PipelineError(
            f"S6b retained only {len(idx)} clip(s) from {len(speakers)} speaker(s); S7-S9 need at least "
            f"{need} speakers (two halves, each split into {k_inner} inner folds). Check that the corpus "
            "folder in Data holds all the videos and that S1-S6b were run on all of them. For a quick "
            "test on a few speakers, use tools/make_pilot.py (at least 4 speakers, tuning.inner_folds: 2).")
    hv = make_halvings(speakers, seeds)
    runs = runs_table(hv)
    out = cfg.step_dir("s7")
    write_json({str(k): v for k, v in hv.items()}, out / "splits.json")
    runs.to_csv(out / "runs.csv", index=False)
    bal = []
    for _, r in runs.iterrows():
        tr, te = run_speakers(hv, r)
        a, b = idx[idx["speaker_id"].isin(tr)], idx[idx["speaker_id"].isin(te)]
        assert not set(tr) & set(te), "speaker leakage between halves"
        bal.append({"run_id": r["run_id"], "seed": r["seed"], "fold": r["fold"],
                    "train_speakers": len(tr), "test_speakers": len(te),
                    "train_clips": len(a), "test_clips": len(b),
                    "train_lies": int(a["label"].sum()), "train_truths": int((1 - a["label"]).sum()),
                    "test_lies": int(b["label"].sum()), "test_truths": int((1 - b["label"]).sum())})
    bal = pd.DataFrame(bal)
    bal.to_csv(out / "split_balance.csv", index=False)
    LOG.info("Created %d runs from seeds %s over %d speakers. No speaker appears in both halves of any run.",
             len(runs), seeds, idx["speaker_id"].nunique())
    LOG.info("Split balance:\n%s", bal.to_string(index=False))
    return runs
