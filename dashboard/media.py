"""Video playback copies, single frames, and the per-frame tracks for the AU frame viewer.

Browsers cannot play .wmv, so the first time a clip is opened a small H.264/AAC .mp4 copy is
made with ffmpeg in outputs/<dataset>/dashboard_cache/. The original files are never changed.
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from phase1.common import Config
from phase1.s4_openface import AU_INTENSITY

from .core import clean, read_csv, read_json, step_path

_locks: dict[str, threading.Lock] = {}

AU_NAMES = {
    "AU01": "Inner brow raiser", "AU02": "Outer brow raiser", "AU04": "Brow lowerer", "AU05": "Upper lid raiser",
    "AU06": "Cheek raiser", "AU07": "Lid tightener", "AU09": "Nose wrinkler", "AU10": "Upper lip raiser",
    "AU12": "Lip corner puller", "AU14": "Dimpler", "AU15": "Lip corner depressor", "AU17": "Chin raiser",
    "AU20": "Lip stretcher", "AU23": "Lip tightener", "AU25": "Lips part", "AU26": "Jaw drop", "AU45": "Blink",
}
LLD_SHOW = ["F0semitoneFrom27.5Hz_sma3nz", "Loudness_sma3", "jitterLocal_sma3nz", "shimmerLocaldB_sma3nz",
            "HNRdBACF_sma3nz", "alphaRatio_sma3", "hammarbergIndex_sma3", "spectralFlux_sma3"]


def clip_sources(cfg: Config, cid: str, source: str = "corpus") -> dict:
    """Where the video and feature files of a clip live."""
    if source == "demo":
        w = cfg.out_root / "demo_predictions" / cid
        vids = [p for p in (w / "_input").glob("*")] if (w / "_input").exists() else []
        return {"video": vids[0] if vids else None, "raw": w / "openface_raw.csv", "au": w / "au_clean.csv",
                "lld": w / "lld_video.csv", "work": w}
    man = read_csv(step_path(cfg, "s1", "manifest.csv"), dtype=str)
    video = None
    if man is not None:
        row = man[man["clip_id"] == cid]
        if not row.empty:
            video = cfg.data_root / row.iloc[0]["video_path"]
    au = step_path(cfg, "s6", "apply", "au_clean", f"{cid}.csv")
    if not au.exists():
        au = step_path(cfg, "s4", "au", f"{cid}.csv")
    return {"video": video, "raw": step_path(cfg, "s4", "raw", f"{cid}.csv"), "au": au,
            "lld": step_path(cfg, "s5", "lld_video", f"{cid}.csv")}


def analysis_fps(cfg: Config, cid: str, source: str = "corpus") -> float:
    """The frame rate OpenFace saw: the target rate if the clip was resampled, else its own."""
    target = float(cfg.get("video.target_fps", 30))
    if source == "demo":
        q = read_json(cfg.out_root / "demo_predictions" / cid / "quality.json") or {}
        return float(q.get("fps_analysis") or target)
    md = read_csv(step_path(cfg, "s2", "metadata.csv"))
    if md is not None:
        r = md[md["clip_id"] == cid]
        if not r.empty and pd.notna(r.iloc[0]["fps"]):
            return target if bool(r.iloc[0]["flag_fps"]) else float(r.iloc[0]["fps"])
    return target


def playback_copy(cfg: Config, cid: str, source: str = "corpus") -> Path:
    src = clip_sources(cfg, cid, source)["video"]
    if src is None or not Path(src).exists():
        raise FileNotFoundError(f"No video file for {cid}")
    cache = cfg.out_root / "dashboard_cache"
    cache.mkdir(parents=True, exist_ok=True)
    dst = cache / f"{source}_{cid}.mp4"
    lock = _locks.setdefault(str(dst), threading.Lock())
    with lock:
        if not dst.exists() or dst.stat().st_mtime < Path(src).stat().st_mtime:
            fps = analysis_fps(cfg, cid, source)
            tmp = dst.with_suffix(".part.mp4")
            cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                   "-vf", f"fps={fps:.6f},scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                   str(tmp)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"ffmpeg could not convert {Path(src).name}: {r.stderr[-300:]}")
            tmp.replace(dst)
    return dst


def frame_jpeg(cfg: Config, cid: str, index: int, source: str = "corpus") -> bytes:
    """Frame `index` (0-based, on the target-fps grid = OpenFace frame index + 1) as JPEG."""
    import cv2
    path = playback_copy(cfg, cid, source)
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(index)))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Frame {index} could not be read")
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return buf.tobytes()


def tracks(cfg: Config, cid: str, source: str = "corpus") -> dict:
    s = clip_sources(cfg, cid, source)
    fps = analysis_fps(cfg, cid, source)
    out: dict = {"clip_id": cid, "fps": fps, "source": source, "au_names": AU_NAMES}
    raw = None
    if s["raw"].exists():
        raw = pd.read_csv(s["raw"])
        raw.columns = [c.strip() for c in raw.columns]
        if "face_id" in raw and raw["face_id"].nunique() > 1:
            raw = raw[raw["face_id"] == raw["face_id"].value_counts().idxmax()]
        raw = raw.sort_values("frame").reset_index(drop=True)
    au = pd.read_csv(s["au"]) if s["au"].exists() else None
    if au is None and raw is not None:
        au = raw
    if au is not None:
        out["n_frames"] = int(len(au))
        out["au"] = {c[:4]: np.round(au[c].to_numpy(dtype=float), 3).tolist() for c in AU_INTENSITY if c in au}
        out["failed"] = au["failed"].astype(int).tolist() if "failed" in au else None
        out["au_cleaned"] = "failed" in au
    if raw is not None:
        out["confidence"] = np.round(raw["confidence"].to_numpy(dtype=float), 3).tolist()
        out["success"] = raw["success"].astype(int).tolist()
        xs = [f"x_{k}" for k in range(68)]
        if all(c in raw for c in xs):
            X = raw[xs].to_numpy(dtype=float)
            Y = raw[[f"y_{k}" for k in range(68)]].to_numpy(dtype=float)
            out["landmarks"] = np.round(np.stack([X, Y], axis=2), 1).tolist()      # [T][68][2]
        else:
            out["landmarks"] = None
        pose = [c for c in ("pose_Rx", "pose_Ry", "pose_Rz") if c in raw]
        out["pose"] = {c: np.round(raw[c].to_numpy(dtype=float), 3).tolist() for c in pose} if pose else None
    if s["lld"].exists():
        lld = pd.read_csv(s["lld"])
        out["lld"] = {c: [None if np.isnan(v) else round(float(v), 4) for v in lld[c].to_numpy(dtype=float)]
                      for c in LLD_SHOW if c in lld}
        out["voiced"] = [None if np.isnan(v) else round(float(v), 2) for v in lld["voiced_fraction"].to_numpy(dtype=float)] \
            if "voiced_fraction" in lld else None
    md = read_csv(step_path(cfg, "s2", "metadata.csv"))
    if md is not None and source == "corpus":
        r = md[md["clip_id"] == cid]
        if not r.empty:
            out["width"], out["height"] = int(r.iloc[0]["width"]), int(r.iloc[0]["height"])
    tr = cfg.out_root / "transcripts" / f"{cid}.json"
    out["transcript"] = read_json(tr)
    return clean(out)


def clip_list(cfg: Config) -> list[dict]:
    man = read_csv(step_path(cfg, "s1", "manifest.csv"), dtype=str)
    items = []
    if man is not None:
        for _, r in man.iterrows():
            cid = r["clip_id"]
            items.append({"clip_id": cid, "source": "corpus", "speaker_id": r.get("speaker_id"),
                          "label": r.get("label_name"),
                          "has_au": step_path(cfg, "s4", "raw", f"{cid}.csv").exists(),
                          "has_lld": step_path(cfg, "s5", "lld_video", f"{cid}.csv").exists(),
                          "has_transcript": (cfg.out_root / "transcripts" / f"{cid}.json").exists()})
    dp = cfg.out_root / "demo_predictions"
    if dp.exists():
        for w in sorted(dp.iterdir()):
            if w.is_dir() and (w / "openface_raw.csv").exists():
                items.append({"clip_id": w.name, "source": "demo", "speaker_id": None, "label": None,
                              "has_au": True, "has_lld": (w / "lld_video.csv").exists(),
                              "has_transcript": (cfg.out_root / "transcripts" / f"{w.name}.json").exists()})
    return items
