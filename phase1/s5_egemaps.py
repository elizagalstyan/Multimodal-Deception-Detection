"""S5 - Acoustic-prosodic features: openSMILE eGeMAPSv02, 25 low-level descriptors (LLDs).

openSMILE computes the 25 eGeMAPS LLDs every 10 ms. They are then averaged onto the video
grid: video frame n covers [n/fps, (n+1)/fps), and every 10 ms LLD frame whose start time
falls in that interval contributes to it (3-4 LLD frames per video frame at 30 fps).

F0 is undefined in unvoiced frames; openSMILE writes 0 there. Those zeros are set to missing
*before* averaging (A8, S5), so a video frame's F0 is the mean of its voiced 10 ms frames, or
missing when none is voiced. `audio.mask_unvoiced` lists the descriptors treated this way
(default: F0 only, as in the protocol; you may add the other *_sma3nz descriptors).

Output (S5_egemaps/):
  lld_10ms/<clip_id>.csv     openSMILE's native output (start_s, end_s, 25 LLDs)
  lld_video/<clip_id>.csv    on the video grid: frame, 25 LLDs, voiced_fraction
  egemaps_config/            copy of the exact eGeMAPSv02 configuration used
  s5_status.csv              clip_id, ok, n_frames_10ms, n_frames_video, voiced_proportion
"""
from __future__ import annotations

import logging
import os
import shutil

import numpy as np
import pandas as pd

from .common import Config, PipelineError, require

LOG = logging.getLogger("phase1")
F0 = "F0semitoneFrom27.5Hz_sma3nz"


def make_smile():
    try:
        import opensmile
    except ImportError as exc:
        raise PipelineError("The 'opensmile' Python package is missing: pip install opensmile") from exc
    return opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                           feature_level=opensmile.FeatureLevel.LowLevelDescriptors)


def to_video_grid(lld: pd.DataFrame, fps: float, n_frames: int | None, mask_cols: list[str]) -> pd.DataFrame:
    """Average 10 ms LLD frames onto the video frame grid."""
    feats = [c for c in lld.columns if c not in ("start_s", "end_s")]
    x = lld[feats].astype(float).copy()
    voiced = (lld[F0] > 0).astype(float) if F0 in lld else pd.Series(np.nan, index=lld.index)
    for c in mask_cols:
        if c in x:
            x.loc[x[c] <= 0, c] = np.nan
    vframe = np.floor(lld["start_s"].to_numpy() * fps + 1e-9).astype(int)
    x["frame"] = vframe
    x["voiced_fraction"] = voiced.to_numpy()
    g = x.groupby("frame").mean()  # NaN-aware mean: masked F0 frames are ignored
    n = int(n_frames) if n_frames and n_frames > 0 else int(vframe.max()) + 1
    g = g.reindex(range(n))  # frames beyond the audio stay missing
    g.index.name = "frame"
    return g.reset_index()


def run(cfg: Config, overwrite: bool = False) -> pd.DataFrame:
    man = pd.read_csv(require(cfg.step_dir("s1", False) / "manifest.csv", "s1"), dtype={"speaker_id": str})
    md = pd.read_csv(require(cfg.step_dir("s2", False) / "metadata.csv", "s2")).set_index("clip_id")
    wav_dir = require(cfg.step_dir("s3", False) / "wav", "s3")
    out = cfg.step_dir("s5")
    d10, dv = out / "lld_10ms", out / "lld_video"
    d10.mkdir(exist_ok=True)
    dv.mkdir(exist_ok=True)
    fps = float(cfg.get("video.target_fps", 30))
    mask_cols = list(cfg.get("audio.mask_unvoiced", [F0]))
    smile = make_smile()
    cfg_dir = out / "egemaps_config"
    if not cfg_dir.exists():
        try:
            shutil.copytree(os.path.dirname(smile.config_path), cfg_dir)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("Could not copy the eGeMAPS config (%s); record the opensmile version instead.", exc)

    # Number of video frames: OpenFace frame count when available, else from S2 metadata.
    au_dir = cfg.step_dir("s4", False) / "au"
    status = []
    for i, r in man.iterrows():
        cid = r["clip_id"]
        wav = wav_dir / f"{cid}.wav"
        try:
            if not wav.exists():
                raise PipelineError("WAV missing (S3 failed for this clip)")
            f10 = d10 / f"{cid}.csv"
            if overwrite or not f10.exists():
                lld = smile.process_file(str(wav)).reset_index()
                lld["start_s"] = lld["start"].dt.total_seconds()
                lld["end_s"] = lld["end"].dt.total_seconds()
                lld = lld.drop(columns=[c for c in ("file", "start", "end") if c in lld])
                cols = ["start_s", "end_s"] + [c for c in lld.columns if c not in ("start_s", "end_s")]
                lld[cols].to_csv(f10, index=False)
            lld = pd.read_csv(f10)
            n_video = None
            if (au_dir / f"{cid}.csv").exists():
                n_video = len(pd.read_csv(au_dir / f"{cid}.csv", usecols=["frame"]))
            elif cid in md.index and pd.notna(md.loc[cid, "n_frames"]):
                n_video = int(md.loc[cid, "n_frames"])
            grid = to_video_grid(lld, fps, n_video, mask_cols)
            grid.to_csv(dv / f"{cid}.csv", index=False)
            status.append({"clip_id": cid, "ok": True, "n_frames_10ms": len(lld),
                           "n_frames_video": len(grid),
                           "voiced_proportion": round(float((lld[F0] > 0).mean()), 4), "error": ""})
        except PipelineError as exc:
            LOG.warning("eGeMAPS failed for %s: %s", cid, exc)
            status.append({"clip_id": cid, "ok": False, "error": str(exc)})
        if (i + 1) % 50 == 0:
            LOG.info("  eGeMAPS %d / %d", i + 1, len(man))
    st = pd.DataFrame(status)
    st.to_csv(out / "s5_status.csv", index=False)
    LOG.info("eGeMAPS: %d ok, %d failed. Median voiced proportion %.3f (logged per clip, A8 Sec. 4)",
             int(st["ok"].sum()), int((~st["ok"]).sum()), st["voiced_proportion"].median())
    return st
