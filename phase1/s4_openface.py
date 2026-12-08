"""S4 - Facial Action Units with OpenFace 2.x FeatureExtraction.

Three ways to run OpenFace, chosen by `openface.mode` in the config:
  local        a FeatureExtraction binary on this machine (Windows release build, or a
               Linux/macOS source build); set `openface.binary`
  docker       an OpenFace Docker image; set `openface.docker_image` and
               `openface.docker_binary` (the binary's path inside the image)
  precomputed  you already ran OpenFace elsewhere (e.g. on another computer); point
               `openface.precomputed_dir` at the folder of <clip_id>.csv files

Videos flagged in S2 as not running at the target frame rate are first resampled to it with
ffmpeg (A8, S2), so that every AU series is on the same 30 fps grid.

Output (S4_openface/):
  raw/<clip_id>.csv     OpenFace's own output (kept unchanged)
  au/<clip_id>.csv      cleaned: frame, timestamp, confidence, success, AU01_r..AU45_r, AU*_c
  commands.log          every command that was run
  s4_status.csv         clip_id, ok, n_frames, mean_confidence, success_rate, error
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from .common import Config, PipelineError, require

LOG = logging.getLogger("phase1")

# The 17 AU intensity outputs of OpenFace 2.x (AU28 has presence only).
AU_INTENSITY = ["AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r", "AU09_r", "AU10_r",
                "AU12_r", "AU14_r", "AU15_r", "AU17_r", "AU20_r", "AU23_r", "AU25_r", "AU26_r",
                "AU45_r"]


def openface_command(cfg: Config, video: Path, out_dir: Path, extra: list[str] | None = None) -> list[str]:
    of = cfg["openface"]
    flags = list(of.get("flags", ["-aus"])) + list(extra or [])
    mode = of["mode"]
    if mode == "local":
        return [str(cfg.resolve(of["binary"])), "-f", str(video), "-out_dir", str(out_dir), *flags]
    if mode == "docker":
        video, out_dir = Path(video).resolve(), Path(out_dir).resolve()
        plat = ["--platform", of["docker_platform"]] if of.get("docker_platform") else []
        # The image's entrypoint is /bin/bash, so the binary is given as the entrypoint; passing
        # it as the command would make bash try to read the binary as a script.
        return ["docker", "run", "--rm", *plat,
                "-v", f"{video.parent}:/in:ro", "-v", f"{out_dir}:/out",
                "--entrypoint", of["docker_binary"], of["docker_image"],
                "-f", f"/in/{video.name}", "-out_dir", "/out", *flags]
    raise PipelineError(f"openface.mode '{mode}' cannot build a command")


def clean_openface_csv(src: Path) -> pd.DataFrame:
    df = pd.read_csv(src)
    df.columns = [c.strip() for c in df.columns]  # OpenFace pads column names with spaces
    if "face_id" in df.columns and df["face_id"].nunique() > 1:
        # FeatureExtraction tracks one face; if several ids appear keep the most frequent one
        main = df["face_id"].value_counts().idxmax()
        df = df[df["face_id"] == main]
    needed = ["frame", "timestamp", "confidence", "success"]
    missing = [c for c in needed + AU_INTENSITY if c not in df.columns]
    if missing:
        raise PipelineError(f"{src.name}: OpenFace output lacks columns {missing}. Was it run with -aus?")
    keep = needed + AU_INTENSITY + sorted(c for c in df.columns if c.startswith("AU") and c.endswith("_c"))
    return df[keep].sort_values("frame").reset_index(drop=True)


def _resample(src: Path, dst: Path, fps: float) -> None:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
           "-vf", f"fps={fps}", "-c:v", "libx264", "-crf", "18", "-an", str(dst)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise PipelineError(f"Resampling {src.name} failed: {res.stderr[:300]}")


def run(cfg: Config, overwrite: bool = False) -> pd.DataFrame:
    if not cfg.get("dataset.has_video", True):
        LOG.info("dataset.has_video is false: S4 is skipped for this audio-only corpus.")
        return pd.DataFrame()
    man = pd.read_csv(require(cfg.step_dir("s1", False) / "manifest.csv", "s1"), dtype={"speaker_id": str})
    md = pd.read_csv(require(cfg.step_dir("s2", False) / "metadata.csv", "s2"))
    flag_fps = dict(zip(md["clip_id"], md["flag_fps"].astype(bool)))
    out = cfg.step_dir("s4")
    raw, au_dir, tmp = out / "raw", out / "au", out / "_resampled"
    for d in (raw, au_dir):
        d.mkdir(exist_ok=True)
    mode = cfg["openface"]["mode"]
    target = float(cfg.get("video.target_fps", 30))
    status = []
    with open(out / "commands.log", "a", encoding="utf-8") as log:
        for i, r in man.iterrows():
            cid = r["clip_id"]
            dst_raw = raw / f"{cid}.csv"
            try:
                if mode == "precomputed":
                    src = cfg.resolve(cfg["openface"]["precomputed_dir"]) / f"{cid}.csv"
                    if not src.exists():
                        raise PipelineError(f"no precomputed file {src}")
                    shutil.copyfile(src, dst_raw)
                elif overwrite or not dst_raw.exists():
                    video = cfg.data_root / r["video_path"]
                    if flag_fps.get(cid, False) and cfg.get("video.resample_if_needed", True):
                        tmp.mkdir(exist_ok=True)
                        rs = tmp / f"{cid}.mp4"
                        _resample(video, rs, target)
                        log.write(f"# resampled {video} -> {rs} at {target} fps\n")
                        video = rs
                    work = out / "_work" / cid
                    work.mkdir(parents=True, exist_ok=True)
                    cmd = openface_command(cfg, video, work)
                    log.write(" ".join(cmd) + "\n")
                    res = subprocess.run(cmd, capture_output=True, text=True,
                                         timeout=int(cfg.get("openface.timeout_s", 3600)))
                    produced = work / f"{Path(video).stem}.csv"
                    if res.returncode != 0 or not produced.exists():
                        raise PipelineError((res.stderr or res.stdout).strip()[-300:])
                    shutil.move(str(produced), dst_raw)
                    shutil.rmtree(work, ignore_errors=True)
                df = clean_openface_csv(dst_raw)
                df.to_csv(au_dir / f"{cid}.csv", index=False)
                status.append({"clip_id": cid, "ok": True, "n_frames": len(df),
                               "mean_confidence": round(float(df["confidence"].mean()), 4),
                               "success_rate": round(float(df["success"].mean()), 4), "error": ""})
            except FileNotFoundError as exc:
                raise PipelineError(f"OpenFace could not be started ({exc}). Check openface.binary / "
                                    "Docker installation (run guide, Step 0).") from exc
            except PipelineError as exc:
                LOG.warning("OpenFace failed for %s: %s", cid, exc)
                status.append({"clip_id": cid, "ok": False, "error": str(exc)[:300]})
            if (i + 1) % 20 == 0:
                LOG.info("  OpenFace %d / %d", i + 1, len(man))
    shutil.rmtree(tmp, ignore_errors=True)
    st = pd.DataFrame(status)
    st.to_csv(out / "s4_status.csv", index=False)
    LOG.info("OpenFace: %d ok, %d failed. Median success rate %.3f, median mean confidence %.3f",
             int(st["ok"].sum()), int((~st["ok"]).sum()),
             st["success_rate"].median(), st["mean_confidence"].median())
    return st
