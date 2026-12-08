"""S6 - Quality screening (A8, Table 2) in three sub-steps.

  s6 --mode describe   LABEL-BLIND. Tracking-quality distributions that you use to fix the
                       OpenFace confidence threshold c and the interpolation gap g. This mode
                       never reads the veracity labels (A8: "blind to labels and before S8").
  s6 --mode apply      Applies the rules once c and g are written into the config, logs every
                       exclusion, and counts exclusions per class and per speaker.
  s6 --mode visual     Draws the seeded random sample of 20 retained clips for the visual
                       check that tracking follows the target speaker, and (optionally) renders
                       OpenFace overlay videos for them.

Rules applied in `apply` (in this order; a clip records every rule it fails):
  R1 inclusion         label, speaker ID, video and audio track present (S1, S2), extraction ok
  R2 tracking failure  failed frame = success == 0 or confidence < c; gaps of failed frames up
                       to g frames are linearly interpolated; longer gaps stay failed. Exclude if
                       more than `max_failed_fraction` (10%) of frames remain failed.
  R3 recording offset  exclude if the SyncNet-style audio-lip offset exceeds +/-2 frames
                       (at the target fps). Requires a SyncNet results file; if none is given
                       the rule is logged as NOT APPLIED, never silently passed.
  R4 minimum length    exclude if fewer than 30 frames (1 s) remain after trimming 15 frames
                       at each end.

Output (S6_screening/):
  describe/  tracking_quality_by_clip.csv, threshold_table.csv, gap_lengths.csv, plots (PNG)
  apply/     screening_by_clip.csv, exclusion_log.csv, exclusions_by_class.csv,
             exclusions_by_speaker.csv, retained_clips.csv, au_clean/<clip_id>.csv
  visual/    visual_check_sample.csv (fill in), overlays/ (if rendered)
"""
from __future__ import annotations

import logging
import subprocess

import numpy as np
import pandas as pd

from .common import LIE, Config, PipelineError, require, utc_now, write_json
from .s4_openface import AU_INTENSITY, openface_command

LOG = logging.getLogger("phase1")


# --------------------------------------------------------------------------- helpers
def run_lengths(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of every run of True values."""
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - start))
            start = None
    if start is not None:
        runs.append((start, len(mask) - start))
    return runs


def failed_mask(df: pd.DataFrame, c: float) -> np.ndarray:
    return ((df["success"].to_numpy() == 0) | (df["confidence"].to_numpy() < c))


def interpolate_short_gaps(df: pd.DataFrame, failed: np.ndarray, g: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Set failed frames to NaN, interpolate runs <= g frames that have valid neighbours on both
    sides, and return (cleaned AU frame, remaining-failed mask)."""
    au = df[AU_INTENSITY].astype(float).copy()
    au.loc[failed, :] = np.nan
    still = failed.copy()
    n = len(au)
    for start, length in run_lengths(failed):
        interior = start > 0 and start + length < n
        if length <= g and interior:
            still[start:start + length] = False
    au_interp = au.interpolate(method="linear", limit_area="inside")
    au_interp.loc[still, :] = np.nan  # long gaps stay missing
    return au_interp, still


def _load_au(cfg: Config, cid: str) -> pd.DataFrame | None:
    p = cfg.step_dir("s4", False) / "au" / f"{cid}.csv"
    return pd.read_csv(p) if p.exists() else None


# --------------------------------------------------------------------------- describe
def describe(cfg: Config) -> pd.DataFrame:
    man = pd.read_csv(require(cfg.step_dir("s1", False) / "manifest.csv", "s1"),
                      usecols=["clip_id", "speaker_id"], dtype=str)  # labels deliberately not loaded
    out = cfg.step_dir("s6") / "describe"
    out.mkdir(exist_ok=True)
    cands = [float(x) for x in cfg.get("screening.candidate_confidence", [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])]
    gap_cands = [int(x) for x in cfg.get("screening.candidate_gaps", [0, 2, 3, 5, 10, 15])]
    max_fail = float(cfg.get("screening.max_failed_fraction", 0.10))
    rows, gaps, thr_rows = [], [], []
    for cid in man["clip_id"]:
        df = _load_au(cfg, cid)
        if df is None:
            continue
        conf = df["confidence"].to_numpy()
        row = {"clip_id": cid, "n_frames": len(df),
               "success_rate": float(df["success"].mean()),
               "conf_mean": float(conf.mean()), "conf_p05": float(np.quantile(conf, .05)),
               "conf_p10": float(np.quantile(conf, .10)), "conf_median": float(np.median(conf))}
        for c in cands:
            fm = failed_mask(df, c)
            row[f"failed_frac_c{c:g}"] = float(fm.mean())
            for start, length in run_lengths(fm):
                gaps.append({"clip_id": cid, "c": c, "gap_length": length})
            for g in gap_cands:
                _, still = interpolate_short_gaps(df, fm, g)
                row[f"remaining_frac_c{c:g}_g{g}"] = float(still.mean())
        rows.append(row)
    q = pd.DataFrame(rows)
    if q.empty:
        raise PipelineError("No OpenFace outputs found. Run S4 first.")
    q.to_csv(out / "tracking_quality_by_clip.csv", index=False)
    pd.DataFrame(gaps).to_csv(out / "gap_lengths.csv", index=False)
    for c in cands:
        for g in gap_cands:
            col = f"remaining_frac_c{c:g}_g{g}"
            thr_rows.append({"c": c, "g": g,
                             "mean_failed_frames_pct": round(100 * q[f"failed_frac_c{c:g}"].mean(), 2),
                             "mean_remaining_failed_pct": round(100 * q[col].mean(), 2),
                             "clips_excluded_at_10pct": int((q[col] > max_fail).sum()),
                             "clips_excluded_pct": round(100 * (q[col] > max_fail).mean(), 1)})
    thr = pd.DataFrame(thr_rows)
    thr.to_csv(out / "threshold_table.csv", index=False)
    _plots(q, pd.DataFrame(gaps), out)
    LOG.info("Label-blind tracking summary over %d clips: median success rate %.3f, median of "
             "per-clip mean confidence %.3f", len(q), q["success_rate"].median(), q["conf_mean"].median())
    LOG.info("Threshold table written to %s. Choose c and g from it (and the plots), write them "
             "into the config under screening.confidence_threshold / screening.max_interp_gap, "
             "and record the reason in your analysis plan before running `s6 --mode apply`.",
             out / "threshold_table.csv")
    return thr


def _plots(q: pd.DataFrame, gaps: pd.DataFrame, out) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(q["conf_mean"], bins=30, color="#4C72B0")
    ax[0].set(title="Per-clip mean OpenFace confidence", xlabel="confidence", ylabel="clips")
    ax[1].hist(q["success_rate"], bins=30, color="#55A868")
    ax[1].set(title="Per-clip tracking success rate", xlabel="share of frames with success = 1")
    fig.tight_layout()
    fig.savefig(out / "confidence_and_success.png", dpi=150)
    plt.close(fig)
    if not gaps.empty:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for c, sub in gaps.groupby("c"):
            vals = np.sort(sub["gap_length"].to_numpy())
            ax.step(vals, np.arange(1, len(vals) + 1) / len(vals), where="post", label=f"c={c:g}")
        ax.set(xscale="log", xlabel="gap length (frames, log scale)", ylabel="cumulative share of gaps",
               title="Length of runs of failed frames")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "gap_length_cdf.png", dpi=150)
        plt.close(fig)


# --------------------------------------------------------------------------- SyncNet
def load_sync_offsets(cfg: Config) -> pd.DataFrame | None:
    s = cfg.get("screening.sync_check", {}) or {}
    if s.get("method", "none") == "none":
        return None
    p = cfg.resolve(s["results_csv"])
    if not p.exists():
        raise PipelineError(f"SyncNet results file {p} not found. Run tools/run_syncnet.py first, "
                            "or set screening.sync_check.method: none (the rule is then logged as "
                            "not applied).")
    d = pd.read_csv(p, dtype={"clip_id": str}).dropna(subset=["av_offset"])
    # SyncNet works at its own frame rate (25 fps in syncnet_python); convert to target frames.
    sfps = float(s.get("syncnet_fps", 25))
    tfps = float(cfg.get("video.target_fps", 30))
    d["offset_ms"] = d["av_offset"] * 1000.0 / sfps
    d["offset_target_frames"] = d["offset_ms"] * tfps / 1000.0
    return d


# --------------------------------------------------------------------------- apply
def apply(cfg: Config) -> pd.DataFrame:
    c = cfg.get("screening.confidence_threshold")
    g = cfg.get("screening.max_interp_gap")
    if c is None or g is None:
        raise PipelineError("screening.confidence_threshold (c) and screening.max_interp_gap (g) are "
                            "not set. Run `s6 --mode describe`, choose them label-blind, write them "
                            "into the config, then rerun.")
    c, g = float(c), int(g)
    max_fail = float(cfg.get("screening.max_failed_fraction", 0.10))
    trim = int(cfg.get("screening.trim_frames", 15))
    min_len = int(cfg.get("screening.min_frames_after_trim", 30))
    max_off = float(cfg.get("screening.max_av_offset_frames", 2))
    has_video = bool(cfg.get("dataset.has_video", True))

    man = pd.read_csv(require(cfg.step_dir("s1", False) / "manifest.csv", "s1"), dtype={"speaker_id": str})
    md = pd.read_csv(require(cfg.step_dir("s2", False) / "metadata.csv", "s2")).set_index("clip_id")
    s5 = pd.read_csv(require(cfg.step_dir("s5", False) / "s5_status.csv", "s5")).set_index("clip_id")
    sync = load_sync_offsets(cfg)
    sync = sync.set_index("clip_id") if sync is not None else None
    out = cfg.step_dir("s6") / "apply"
    au_out = out / "au_clean"
    au_out.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, r in man.iterrows():
        cid = r["clip_id"]
        fails, info = [], {"clip_id": cid, "speaker_id": r["speaker_id"], "label": r["label"]}
        # R1 inclusion
        if pd.isna(r["label"]):
            fails.append("R1_no_label")
        if pd.isna(r["speaker_id"]) or str(r["speaker_id"]) in ("", "nan"):
            fails.append("R1_no_speaker")
        if bool(md.loc[cid, "flag_no_audio"]) if cid in md.index else True:
            fails.append("R1_no_audio")
        if has_video and (bool(md.loc[cid, "flag_no_video"]) if cid in md.index else True):
            fails.append("R1_no_video")
        if not (cid in s5.index and bool(s5.loc[cid, "ok"])):
            fails.append("R1_egemaps_failed")
        n_frames = None
        if has_video:
            df = _load_au(cfg, cid)
            if df is None:
                fails.append("R1_openface_failed")
            else:
                fm = failed_mask(df, c)
                au_clean, still = interpolate_short_gaps(df, fm, g)
                info["failed_frac_raw"] = round(float(fm.mean()), 4)
                info["failed_frac_after_interp"] = round(float(still.mean()), 4)
                info["n_interpolated"] = int(fm.sum() - still.sum())
                # R2 tracking failure
                if still.mean() > max_fail:
                    fails.append("R2_tracking_failure")
                au_clean.insert(0, "frame", df["frame"].to_numpy())
                au_clean["failed"] = still.astype(int)
                au_clean.to_csv(au_out / f"{cid}.csv", index=False)
                n_frames = len(df)
            # R3 recording offset
            if sync is None:
                info["av_offset_frames"] = None
                info["R3_status"] = "not_applied"
            elif cid not in sync.index:
                info["R3_status"] = "missing_result"
                fails.append("R3_offset_unavailable")
            else:
                off = float(sync.loc[cid, "offset_target_frames"])
                info["av_offset_frames"] = round(off, 2)
                info["R3_status"] = "applied"
                if abs(off) > max_off:
                    fails.append("R3_recording_offset")
        else:
            info["R3_status"] = "not_applicable_audio_only"
            n_frames = int(s5.loc[cid, "n_frames_video"]) if cid in s5.index and s5.loc[cid, "ok"] else None
        # R4 minimum length
        if n_frames is not None:
            info["n_frames_after_trim"] = max(0, n_frames - 2 * trim)
            if n_frames - 2 * trim < min_len:
                fails.append("R4_too_short")
        info["voiced_proportion"] = s5.loc[cid, "voiced_proportion"] if cid in s5.index else None
        info["excluded"] = bool(fails)
        info["reasons"] = ";".join(fails)
        rows.append(info)

    sc = pd.DataFrame(rows)
    sc.to_csv(out / "screening_by_clip.csv", index=False)
    log = sc[sc["excluded"]].copy()
    log["first_reason"] = log["reasons"].str.split(";").str[0]
    log.to_csv(out / "exclusion_log.csv", index=False)
    sc[~sc["excluded"]][["clip_id", "speaker_id", "label"]].to_csv(out / "retained_clips.csv", index=False)

    # Counts per class and per speaker (labels used only to count, after the rules ran).
    sc["class"] = np.where(sc["label"] == LIE, "lie", "truth")
    by_class = sc.groupby("class").agg(clips=("clip_id", "size"), excluded=("excluded", "sum"))
    reasons = sc.assign(reason=sc["reasons"].str.split(";")).explode("reason")
    reasons = reasons[reasons["reason"].fillna("") != ""]
    if not reasons.empty:
        by_class = by_class.join(pd.crosstab(reasons["class"], reasons["reason"]), how="left").fillna(0)
    by_class.to_csv(out / "exclusions_by_class.csv")
    by_spk = sc.groupby("speaker_id").agg(clips=("clip_id", "size"), excluded=("excluded", "sum"))
    by_spk["retained"] = by_spk["clips"] - by_spk["excluded"]
    by_spk.to_csv(out / "exclusions_by_speaker.csv")

    deviations = []
    if has_video and sync is None:
        deviations.append("R3 (SyncNet-style recording-offset check) not applied: no SyncNet results.")
    summary = {"created_utc": utc_now(), "c": c, "g": g, "max_failed_fraction": max_fail,
               "trim_frames": trim, "min_frames_after_trim": min_len, "max_av_offset_frames": max_off,
               "n_clips": int(len(sc)), "n_excluded": int(sc["excluded"].sum()),
               "n_retained": int((~sc["excluded"]).sum()),
               "n_speakers_retained": int(sc.loc[~sc["excluded"], "speaker_id"].nunique()),
               "n_speakers_lost": int((by_spk["retained"] == 0).sum()),
               "deviations": deviations}
    write_json(summary, out / "s6_summary.json")
    LOG.info("Screening (c=%.2f, g=%d): %d clips, %d excluded, %d retained, %d speakers retained",
             c, g, summary["n_clips"], summary["n_excluded"], summary["n_retained"],
             summary["n_speakers_retained"])
    LOG.info("Exclusions by class:\n%s", by_class.to_string())
    for d in deviations:
        LOG.warning("PROTOCOL DEVIATION: %s", d)
    return sc


# --------------------------------------------------------------------------- visual
def visual(cfg: Config, render: bool = False) -> pd.DataFrame:
    ret = pd.read_csv(require(cfg.step_dir("s6", False) / "apply" / "retained_clips.csv", "s6 --mode apply"),
                      dtype={"speaker_id": str})
    man = pd.read_csv(cfg.step_dir("s1", False) / "manifest.csv", dtype={"speaker_id": str})
    n = min(int(cfg.get("screening.visual_check_n", 20)), len(ret))
    seed = int(cfg.get("screening.visual_check_seed", 1))
    sample = ret.sample(n=n, random_state=seed)[["clip_id", "speaker_id"]].merge(
        man[["clip_id", "video_path"]], on="clip_id")
    sample["tracking_follows_target_speaker (yes/no)"] = ""
    sample["notes"] = ""
    out = cfg.step_dir("s6") / "visual"
    out.mkdir(exist_ok=True)
    sample.to_csv(out / "visual_check_sample.csv", index=False)
    LOG.info("Visual-check sample of %d clips (seed %d) written to %s", n, seed, out / "visual_check_sample.csv")
    if render:
        if cfg["openface"]["mode"] == "precomputed":
            raise PipelineError("Overlay rendering needs openface.mode local or docker.")
        ov = out / "overlays"
        ov.mkdir(exist_ok=True)
        for _, r in sample.iterrows():
            cmd = openface_command(cfg, cfg.data_root / r["video_path"], ov, extra=["-tracked"])
            cmd = [x for x in cmd if x != "-aus"] if "-aus" in cmd else cmd
            subprocess.run(cmd, capture_output=True, text=True)
        LOG.info("Overlay videos (landmarks drawn by OpenFace) written to %s", ov)
    return sample


def run(cfg: Config, mode: str = "describe", render: bool = False):
    if mode == "describe":
        if not cfg.get("dataset.has_video", True):
            LOG.info("Audio-only corpus: no tracking quality to describe.")
            return None
        return describe(cfg)
    if mode == "apply":
        return apply(cfg)
    if mode == "visual":
        return visual(cfg, render)
    raise PipelineError(f"Unknown S6 mode '{mode}' (describe | apply | visual)")

