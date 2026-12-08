"""S6b - Assemble the analysis-ready feature set (feature aggregation).

For every retained clip, the cleaned AU series (S6) and the eGeMAPS series on the video grid
(S5) are put side by side frame by frame with NO shift (Phase 1 is unsynchronised), cut to
the shorter of the two, and trimmed by `trim_frames` (15) at each end, so that Phase 2's
shifted inputs will have exactly the same length (A8, "Held constant").

Output (S6b_features/):
  clips/<clip_id>.npz       au [T x 17], lld [T x 25], voiced [T]; aligned at tau = 0 and
                            stored before trimming (trimming is applied when models load
                            them); missing values are NaN
  feature_index.csv         clip_id, speaker_id, label, n_frames, duration_s, missing shares
  feature_names.json        column order of `au` and `lld`
  clip_functionals.csv      per clip: mean and SD of every AU and LLD (descriptive)
  corpus_feature_summary.csv  per feature over the corpus: mean, SD, share missing
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .common import Config, PipelineError, require, write_json
from .s4_openface import AU_INTENSITY

LOG = logging.getLogger("phase1")


def run(cfg: Config) -> pd.DataFrame:
    s6 = cfg.step_dir("s6", False) / "apply"
    ret = pd.read_csv(require(s6 / "retained_clips.csv", "s6 --mode apply"), dtype={"speaker_id": str})
    lld_dir = require(cfg.step_dir("s5", False) / "lld_video", "s5")
    out = cfg.step_dir("s6b")
    cdir = out / "clips"
    cdir.mkdir(exist_ok=True)
    trim = int(cfg.get("screening.trim_frames", 15))
    fps = float(cfg.get("video.target_fps", 30))
    has_video = bool(cfg.get("dataset.has_video", True))

    lld_names = None
    index, funcs = [], []
    for _, r in ret.iterrows():
        cid = r["clip_id"]
        lld = pd.read_csv(lld_dir / f"{cid}.csv")
        voiced = lld.pop("voiced_fraction").to_numpy(dtype=np.float32)
        lld = lld.drop(columns=["frame"])
        lld_names = lld_names or list(lld.columns)
        L = lld.to_numpy(dtype=np.float32)
        if has_video:
            au = pd.read_csv(s6 / "au_clean" / f"{cid}.csv")
            A = au[AU_INTENSITY].to_numpy(dtype=np.float32)
        else:
            A = np.zeros((len(L), 0), dtype=np.float32)
        T = min(len(A), len(L)) if has_video else len(L)
        A, L, V = A[:T], L[:T], voiced[:T]
        if T - 2 * trim <= 0:
            raise PipelineError(f"{cid}: no frames left after trimming; S6 should have excluded it.")
        # Stored UNTRIMMED (aligned, tau = 0) so that Phase 2 can shift the acoustic stream by up
        # to `trim` frames before trimming; models.build_input applies the trimming.
        np.savez_compressed(cdir / f"{cid}.npz", au=A, lld=L, voiced=V)
        A, L, V = A[trim:T - trim], L[trim:T - trim], V[trim:T - trim]
        index.append({"clip_id": cid, "speaker_id": r["speaker_id"], "label": int(r["label"]),
                      "n_frames": len(L), "duration_s": round(len(L) / fps, 2),
                      "au_missing_share": round(float(np.isnan(A).any(axis=1).mean()), 4) if A.size else 0.0,
                      "lld_missing_share": round(float(np.isnan(L).mean()), 4)})
        f = {"clip_id": cid}
        for j, n in enumerate(AU_INTENSITY if has_video else []):
            f[f"{n}_mean"], f[f"{n}_sd"] = np.nanmean(A[:, j]), np.nanstd(A[:, j])
        for j, n in enumerate(lld_names):
            col = L[:, j]
            ok = ~np.isnan(col)
            f[f"{n}_mean"] = float(col[ok].mean()) if ok.any() else np.nan
            f[f"{n}_sd"] = float(col[ok].std()) if ok.any() else np.nan
        funcs.append(f)

    idx = pd.DataFrame(index)
    idx.to_csv(out / "feature_index.csv", index=False)
    write_json({"au": AU_INTENSITY if has_video else [], "lld": lld_names, "fps": fps,
                "trim_frames": trim}, out / "feature_names.json")
    fdf = pd.DataFrame(funcs)
    fdf.to_csv(out / "clip_functionals.csv", index=False)
    summ = []
    for col in [c for c in fdf.columns if c.endswith("_mean")]:
        summ.append({"feature": col[:-5], "corpus_mean_of_clip_means": fdf[col].mean(),
                     "sd_of_clip_means": fdf[col].std(), "clips_all_missing": int(fdf[col].isna().sum())})
    pd.DataFrame(summ).to_csv(out / "corpus_feature_summary.csv", index=False)
    LOG.info("Assembled %d clips: %d AU + %d LLD channels, median length %d frames (%.1f s) after trimming",
             len(idx), len(AU_INTENSITY) if has_video else 0, len(lld_names or []),
             int(idx["n_frames"].median()), idx["n_frames"].median() / fps)
    return idx
