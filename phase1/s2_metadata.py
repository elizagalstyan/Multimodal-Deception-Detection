"""S2 - Read technical metadata from every file with ffprobe.

Output (S2_metadata/):
  metadata.csv     per clip: fps, width, height, duration_s, n_frames, has_video, has_audio,
                   audio_sample_rate, audio_channels, codecs, and flags:
                   flag_fps (not the target frame rate -> resampled in S4),
                   flag_no_audio / flag_no_video (fail the inclusion rule in S6)
  s2_summary.json  distribution of frame rates / resolutions / durations and flag counts
"""
from __future__ import annotations

import json
import logging
import subprocess
from fractions import Fraction

import pandas as pd

from .common import Config, PipelineError, require, write_json

LOG = logging.getLogger("phase1")


def ffprobe(path) -> dict:
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
           str(path)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except FileNotFoundError as exc:
        raise PipelineError("ffprobe not found. Install ffmpeg (see the run guide, Step 0).") from exc
    if res.returncode != 0:
        return {"error": res.stderr.strip()}
    return json.loads(res.stdout)


def _rate(s: str | None) -> float | None:
    try:
        return float(Fraction(s)) if s and s != "0/0" else None
    except (ValueError, ZeroDivisionError):
        return None


def describe(path) -> dict:
    info = ffprobe(path)
    if "error" in info:
        return {"probe_error": info["error"]}
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    fmt = info.get("format", {})
    row = {
        "has_video": v is not None,
        "has_audio": a is not None,
        "duration_s": float(fmt.get("duration", "nan")),
        "container": fmt.get("format_name"),
    }
    if v is not None:
        fps = _rate(v.get("avg_frame_rate")) or _rate(v.get("r_frame_rate"))
        row.update({
            "fps": fps,
            "fps_r": _rate(v.get("r_frame_rate")),
            "width": v.get("width"),
            "height": v.get("height"),
            "n_frames": int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None,
            "video_codec": v.get("codec_name"),
        })
    if a is not None:
        row.update({
            "audio_sample_rate": int(a.get("sample_rate", 0)) or None,
            "audio_channels": a.get("channels"),
            "audio_codec": a.get("codec_name"),
        })
    return row


def run(cfg: Config) -> pd.DataFrame:
    man = pd.read_csv(require(cfg.step_dir("s1", False) / "manifest.csv", "s1"), dtype={"speaker_id": str})
    out = cfg.step_dir("s2")
    target = float(cfg.get("video.target_fps", 30))
    has_video_expected = bool(cfg.get("dataset.has_video", True))
    rows = []
    for i, r in man.iterrows():
        d = describe(cfg.data_root / r["video_path"])
        d["clip_id"] = r["clip_id"]
        rows.append(d)
        if (i + 1) % 50 == 0:
            LOG.info("  probed %d / %d", i + 1, len(man))
    md = pd.DataFrame(rows)
    for col in ("fps", "has_video", "has_audio", "duration_s"):
        if col not in md:
            md[col] = None
    md["flag_no_video"] = ~md["has_video"].fillna(False).astype(bool) if has_video_expected else False
    md["flag_no_audio"] = ~md["has_audio"].fillna(False).astype(bool)
    # Any clip whose frame rate differs from the target by more than video.fps_tolerance is resampled
    # to exactly the target in S4 (e.g. 29.97 -> 30 fps), so AU and acoustic frames stay aligned.
    tol = float(cfg.get("video.fps_tolerance", 0.001))
    md["flag_fps"] = md["fps"].notna() & ((md["fps"] - target).abs() > tol)
    if "n_frames" not in md:
        md["n_frames"] = float("nan")
    # Some containers (e.g. .wmv) do not store a frame count; estimate it from duration x fps.
    md["n_frames"] = pd.to_numeric(md["n_frames"], errors="coerce").fillna(
        (pd.to_numeric(md["duration_s"], errors="coerce") * pd.to_numeric(md["fps"], errors="coerce")).round())
    md = man[["clip_id"]].merge(md, on="clip_id", how="left")
    md.to_csv(out / "metadata.csv", index=False)

    summary = {
        "target_fps": target,
        "fps_values": md["fps"].round(3).value_counts(dropna=False).to_dict(),
        "resolutions": (md.get("width").astype(str) + "x" + md.get("height").astype(str)).value_counts().to_dict()
        if "width" in md else {},
        "duration_s": md["duration_s"].describe().round(2).to_dict(),
        "total_hours": round(float(md["duration_s"].sum()) / 3600, 3),
        "audio_sample_rates": md.get("audio_sample_rate", pd.Series(dtype=float)).value_counts(dropna=False).to_dict(),
        "n_flag_fps": int(md["flag_fps"].sum()),
        "n_flag_no_audio": int(md["flag_no_audio"].sum()),
        "n_flag_no_video": int(pd.Series(md["flag_no_video"]).sum()),
        "n_probe_errors": int(md.get("probe_error", pd.Series(dtype=object)).notna().sum()),
    }
    write_json(summary, out / "s2_summary.json")
    LOG.info("Frame rates: %s", summary["fps_values"])
    LOG.info("Durations (s): mean %.1f, min %.1f, max %.1f; total %.2f h",
             summary["duration_s"].get("mean", float("nan")), summary["duration_s"].get("min", float("nan")),
             summary["duration_s"].get("max", float("nan")), summary["total_hours"])
    LOG.info("Flags: not %.0f fps = %d, no audio = %d, no video = %d", target,
             summary["n_flag_fps"], summary["n_flag_no_audio"], summary["n_flag_no_video"])
    return md
