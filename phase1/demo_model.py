"""Demo model: one prediction for a single new video (dashboard "Predict" section).

NOT PART OF THE ASSIGNMENT 8 PROTOCOL. The thesis results are the out-of-sample predictions of
S9 (each clip predicted by models that never saw its speaker). This module exists so that a
single uploaded video can be given a P(lie) by the dashboard. It must not be reported as a
result.

  train(cfg)               fits one model per trained condition on ALL retained clips of the
                           corpus, with the hyperparameters that S8 selected most often across
                           the ten runs (ties: higher mean inner MCC). Seed = training.init_seed.
  extract_single(cfg, v)   runs the S2-S6 processing for one video file, with the corpus
                           settings (fps, sample rate, OpenFace flags, c, g, trimming).
  predict(cfg, folder)     applies the saved demo models to an extracted video.

Output: <output_root>/<dataset>/demo_model/  {condition}.pt, {condition}_norm.npz, meta.json
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .common import Config, PipelineError, read_json, require, utc_now, write_json
from .models import (CONDITIONS_TRAINED, Standardiser, _torch, build_input, device_of, load_corpus,
                     make_model, predict_probs, train_model)
from .s2_metadata import describe as probe
from .s4_openface import AU_INTENSITY, clean_openface_csv, openface_command
from .s5_egemaps import make_smile, to_video_grid
from .s6_screening import failed_mask, interpolate_short_gaps

LOG = logging.getLogger("phase1")
DISCLAIMER = ("Demo prediction from a model trained on every retained clip of the corpus. Not part of "
              "the Assignment 8 protocol and not a thesis result; the thesis results are the "
              "speaker-grouped out-of-sample predictions of S9.")


def model_dir(cfg: Config) -> Path:
    return cfg.out_root / "demo_model"


# --------------------------------------------------------------------------- training
def _choose_params(sel: dict, tuning_log: Path, cond: str) -> dict:
    picks = [v[cond] for v in sel.values() if cond in v]
    if not picks:
        raise PipelineError(f"S8 has no selected parameters for {cond}; run S8 first.")
    counts = Counter(p["config_id"] for p in picks)
    top = max(counts.values())
    tied = [cid for cid, n in counts.items() if n == top]
    if len(tied) > 1 and tuning_log.exists():
        t = pd.read_csv(tuning_log)
        t = t[(t["condition"] == cond) & (t["config_id"].isin(tied))]
        tied = [int(t.groupby("config_id")["inner_mcc_mean"].mean().idxmax())]
    return next(p for p in picks if p["config_id"] == tied[0])


def train(cfg: Config) -> dict:
    corpus = load_corpus(cfg)
    sel = read_json(require(cfg.step_dir("s8", False) / "selected_params.json", "s8"))
    tlog = cfg.step_dir("s8", False) / "tuning_log.csv"
    mcfg = cfg.get("model", {})
    dev = device_of(cfg)
    seed = int(cfg.get("training.init_seed", 1000))
    out = model_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    clips = corpus.index["clip_id"].tolist()
    y = corpus.labels(clips)
    torch = _torch()
    meta = {"created_utc": utc_now(), "disclaimer": DISCLAIMER, "dataset": cfg.name,
            "n_clips": len(clips), "n_speakers": int(corpus.index["speaker_id"].nunique()),
            "trained_on_clips": clips, "seed": seed, "trim_frames": corpus.trim, "conditions": {}}
    for cond in CONDITIONS_TRAINED:
        params = _choose_params(sel, tlog, cond)
        X = [build_input(corpus, c, cond) for c in clips]
        st = Standardiser().fit(X)
        X = [st.transform(x) for x in X]
        LOG.info("Demo model %s: %d clips, params %s", cond, len(X), params)
        model, _ = train_model(X, y, params, mcfg, seed, dev)
        torch.save(model.state_dict(), out / f"{cond}.pt")
        np.savez(out / f"{cond}_norm.npz", mu=st.mu, sd=st.sd)
        meta["conditions"][cond] = {"params": params, "in_channels": int(X[0].shape[1])}
    write_json(meta, out / "meta.json")
    LOG.info("Demo models written to %s", out)
    return meta


# --------------------------------------------------------------------------- single video
def _run(cmd: list[str], what: str, timeout: int = 3600) -> None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise PipelineError(f"{what}: could not start {cmd[0]} ({exc})") from exc
    if res.returncode != 0:
        raise PipelineError(f"{what} failed: {(res.stderr or res.stdout).strip()[-400:]}")


def parse_name(cfg: Config, stem: str) -> dict:
    """Speaker / label fields from the file name, when it follows the corpus pattern."""
    a = cfg.get("dataset.adapter_options", {}) or {}
    pat = a.get("pattern")
    if not pat:
        return {}
    m = re.search(pat, stem)
    if not m:
        return {}
    g = m.groupdict()
    out = {k: v for k, v in g.items() if k != "veracity"}
    lab = None
    for k, v in (a.get("label_map") or {}).items():
        if str(g.get("veracity", "")).lower() == str(k).lower():
            lab = 1 if str(v).lower() in ("1", "lie", "deceptive") else 0
    out["label"] = lab
    out["speaker_id"] = "".join(g.get(k, "") for k in a.get("speaker_fields", []))
    return out


def extract_single(cfg: Config, video: Path, work: Path, log=print) -> dict:
    """S2-S6 for one file, written to `work`. Returns a quality summary."""
    work.mkdir(parents=True, exist_ok=True)
    meta = probe(video)
    if "probe_error" in meta:
        raise PipelineError(f"ffprobe could not read {video.name}: {meta['probe_error']}")
    if not meta.get("has_audio"):
        raise PipelineError("The video has no audio track.")
    target = float(cfg.get("video.target_fps", 30))
    src = video
    if meta.get("fps") and abs(float(meta["fps"]) - target) > float(cfg.get("video.fps_tolerance", 0.001)):  # as S2
        log(f"Resampling {meta['fps']:.2f} fps -> {target:g} fps")
        src = work / "resampled.mp4"
        _run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
              "-vf", f"fps={target}", "-c:v", "libx264", "-crf", "18", "-an", str(src)], "Resampling")
    # S3 audio
    wav = work / "audio.wav"
    sr = int(cfg.get("audio.sample_rate", 16000))
    log("Extracting audio (ffmpeg)")
    _run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-vn",
          "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(wav)], "Audio extraction")
    # S4 OpenFace
    raw = work / "openface_raw.csv"
    mode = cfg["openface"]["mode"]
    if mode == "precomputed":
        pre = cfg.resolve(cfg["openface"]["precomputed_dir"]) / f"{video.stem}.csv"
        if not pre.exists():
            raise PipelineError(f"openface.mode is 'precomputed' and {pre} does not exist.")
        shutil.copyfile(pre, raw)
    else:
        log("Running OpenFace (this is the slow step)")
        of_out = work / "_openface"
        of_out.mkdir(exist_ok=True)
        _run(openface_command(cfg, src, of_out), "OpenFace", int(cfg.get("openface.timeout_s", 3600)))
        produced = of_out / f"{Path(src).stem}.csv"
        if not produced.exists():
            raise PipelineError("OpenFace finished but wrote no CSV.")
        shutil.move(str(produced), raw)
        shutil.rmtree(of_out, ignore_errors=True)
    au = clean_openface_csv(raw)
    # S5 eGeMAPS
    log("Computing eGeMAPS (openSMILE)")
    lld = make_smile().process_file(str(wav)).reset_index()
    lld["start_s"] = lld["start"].dt.total_seconds()
    lld["end_s"] = lld["end"].dt.total_seconds()
    lld = lld.drop(columns=[c for c in ("file", "start", "end") if c in lld])
    grid = to_video_grid(lld, target, len(au), list(cfg.get("audio.mask_unvoiced", [])))
    grid.to_csv(work / "lld_video.csv", index=False)
    # S6 screening with the corpus thresholds
    c, g = cfg.get("screening.confidence_threshold"), cfg.get("screening.max_interp_gap")
    if c is None or g is None:
        raise PipelineError("Set c and g (screening section) before predicting single videos.")
    fm = failed_mask(au, float(c))
    au_clean, still = interpolate_short_gaps(au, fm, int(g))
    au_clean.insert(0, "frame", au["frame"].to_numpy())
    au_clean["failed"] = still.astype(int)
    au_clean.to_csv(work / "au_clean.csv", index=False)
    trim = int(cfg.get("screening.trim_frames", 15))
    q = {"n_frames": int(len(au)), "fps_source": meta.get("fps"), "resampled": src != video,
         "fps_analysis": target if src != video else meta.get("fps"), "duration_s": meta.get("duration_s"),
         "failed_frac_after_interp": round(float(still.mean()), 4),
         "would_be_excluded": bool(still.mean() > float(cfg.get("screening.max_failed_fraction", 0.10))
                                   or len(au) - 2 * trim < int(cfg.get("screening.min_frames_after_trim", 30))),
         "voiced_proportion": round(float((lld["F0semitoneFrom27.5Hz_sma3nz"] > 0).mean()), 4)}
    write_json(q, work / "quality.json")
    return q


def predict(cfg: Config, work: Path) -> dict:
    md = model_dir(cfg)
    meta = read_json(require(md / "meta.json", "the demo-model training (dashboard: Predict > Train demo model)"))
    torch = _torch()
    dev = device_of(cfg)
    names = read_json(cfg.step_dir("s6b", False) / "feature_names.json")
    au = pd.read_csv(work / "au_clean.csv")
    lld = pd.read_csv(work / "lld_video.csv")
    A = au[AU_INTENSITY].to_numpy(dtype=np.float32)
    L = lld[names["lld"]].to_numpy(dtype=np.float32)
    T = min(len(A), len(L))
    k = int(meta["trim_frames"])
    if T - 2 * k <= 0:
        raise PipelineError("The clip is too short after trimming.")
    A, L = A[k:T - k], L[k:T - k]
    inputs = {"au_only": A, "audio_only": L, "early_zero": np.concatenate([A, L], axis=1)}
    mcfg = cfg.get("model", {})
    probs = {}
    for cond, info in meta["conditions"].items():
        nz = np.load(md / f"{cond}_norm.npz")
        st = Standardiser()
        st.mu, st.sd = nz["mu"], nz["sd"]
        model = make_model(info["in_channels"], int(info["params"]["channels"]), int(mcfg.get("kernel_size", 5)),
                           tuple(mcfg.get("dilations", (1, 2, 4))), float(info["params"]["dropout"])).to(dev)
        model.load_state_dict(torch.load(md / f"{cond}.pt", map_location=dev))
        probs[cond] = float(predict_probs(model, [st.transform(inputs[cond])], mcfg, device=dev)[0])
    if "au_only" in probs and "audio_only" in probs:
        probs["late_fusion"] = (probs["au_only"] + probs["audio_only"]) / 2
    thr = float(cfg.get("evaluation.threshold", 0.5))
    res = {"created_utc": utc_now(), "disclaimer": DISCLAIMER,
           "probabilities": probs, "predictions": {c: int(p >= thr) for c, p in probs.items()},
           "threshold": thr, "model_created_utc": meta["created_utc"],
           "trained_on_clips": len(meta["trained_on_clips"])}
    write_json(res, work / "prediction.json")
    return res


def in_training_set(cfg: Config, clip_id: str) -> bool:
    p = model_dir(cfg) / "meta.json"
    return p.exists() and clip_id in json.loads(p.read_text())["trained_on_clips"]
