"""S3 - Extract the audio track of every clip to mono 16-bit PCM WAV with ffmpeg.

The tool (ffmpeg) and the sample rate are fixed in the config (`audio.sample_rate`); the
protocol lists them as unresolved until installation (A8, Table 9), so record the final
choice there and do not change it after S5 has been run.

Output (S3_audio/):
  wav/<clip_id>.wav   mono WAV at the configured sample rate
  commands.log        the exact ffmpeg command for every clip, plus the ffmpeg version
  s3_status.csv       clip_id, ok, seconds, error
"""
from __future__ import annotations

import logging
import subprocess

import pandas as pd

from .common import Config, PipelineError, require, tool_version

LOG = logging.getLogger("phase1")


def run(cfg: Config, overwrite: bool = False) -> pd.DataFrame:
    man = pd.read_csv(require(cfg.step_dir("s1", False) / "manifest.csv", "s1"), dtype={"speaker_id": str})
    out = cfg.step_dir("s3")
    wav_dir = out / "wav"
    wav_dir.mkdir(exist_ok=True)
    sr = int(cfg.get("audio.sample_rate", 16000))
    status = []
    with open(out / "commands.log", "a", encoding="utf-8") as log:
        log.write(f"# {tool_version(['ffmpeg', '-version'])}\n")
        for i, r in man.iterrows():
            dst = wav_dir / f"{r['clip_id']}.wav"
            if dst.exists() and not overwrite:
                status.append({"clip_id": r["clip_id"], "ok": True, "error": "exists (skipped)"})
                continue
            cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                   "-i", str(cfg.data_root / r["video_path"]),
                   "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)]
            log.write(" ".join(cmd) + "\n")
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            except FileNotFoundError as exc:
                raise PipelineError("ffmpeg not found. Install it first (run guide, Step 0).") from exc
            ok = res.returncode == 0 and dst.exists()
            status.append({"clip_id": r["clip_id"], "ok": ok, "error": "" if ok else res.stderr.strip()[:300]})
            if not ok:
                LOG.warning("Audio extraction failed for %s: %s", r["clip_id"], res.stderr.strip()[:200])
            if (i + 1) % 50 == 0:
                LOG.info("  extracted %d / %d", i + 1, len(man))
    st = pd.DataFrame(status)
    st.to_csv(out / "s3_status.csv", index=False)
    LOG.info("Audio extracted: %d ok, %d failed (sample rate %d Hz, mono, PCM 16-bit)",
             int(st["ok"].sum()), int((~st["ok"]).sum()), sr)
    return st
