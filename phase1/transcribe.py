"""Transcripts with Whisper, run locally (faster-whisper). Dashboard helper, not a protocol step.

The audio never leaves the computer: faster-whisper downloads the model weights once (from
Hugging Face) and then runs offline on the CPU (or a CUDA GPU).

  python run.py --config configs/mu3d.yaml transcribe                    # every clip in S1
  python run.py --config configs/mu3d.yaml transcribe --clip BF001_1PT   # one clip (or a,b,c)

Output (<output_root>/<dataset>/transcripts/):
  <clip_id>.json   segments (start, end, text) and words with timestamps, model, language
  <clip_id>.srt    subtitles
  <clip_id>.txt    plain text
  transcripts.csv  one row per clip: clip_id, model, language, n_words, duration_s, text
"""
from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from .common import Config, PipelineError, require, utc_now, write_json

LOG = logging.getLogger("phase1")


def out_dir(cfg: Config) -> Path:
    d = cfg.out_root / "transcripts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def load_model(model_size: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise PipelineError("faster-whisper is not installed: pip install faster-whisper") from exc
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        dev = "cpu"
    try:
        return WhisperModel(model_size, device=dev, compute_type="float16" if dev == "cuda" else "int8")
    except Exception as exc:  # noqa: BLE001  (download or load failure)
        raise PipelineError(
            f"Could not load the Whisper model '{model_size}' ({exc.__class__.__name__}: {str(exc)[:200]}). "
            "On first use it is downloaded from huggingface.co, so this computer needs internet access once; "
            "after that it runs offline.") from exc


def transcribe_file(model, wav: Path, language: str | None) -> dict:
    segs, info = model.transcribe(str(wav), language=None if language in (None, "auto") else language,
                                  word_timestamps=True, vad_filter=False, beam_size=5)
    segments = []
    for s in segs:
        segments.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(),
                         "words": [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word.strip(),
                                    "p": round(w.probability, 3)} for w in (s.words or [])]})
    return {"language": info.language, "language_probability": round(info.language_probability, 3),
            "duration_s": round(info.duration, 2), "segments": segments}


def write_outputs(d: Path, cid: str, res: dict) -> None:
    write_json(res, d / f"{cid}.json")
    (d / f"{cid}.txt").write_text(" ".join(s["text"] for s in res["segments"]).strip() + "\n", encoding="utf-8")
    srt = []
    for i, s in enumerate(res["segments"], 1):
        srt += [str(i), f"{_srt_time(s['start'])} --> {_srt_time(s['end'])}", s["text"], ""]
    (d / f"{cid}.srt").write_text("\n".join(srt), encoding="utf-8")


def _wav_for(cfg: Config, cid: str, video: Path, tmp: Path) -> Path:
    wav = cfg.step_dir("s3", False) / "wav" / f"{cid}.wav"
    if wav.exists():
        return wav
    dst = tmp / f"{cid}.wav"
    res = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
                          "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise PipelineError(f"ffmpeg could not extract audio from {video.name}: {res.stderr[-300:]}")
    return dst


def run(cfg: Config, clip: str | None = None, model_size: str = "small", language: str | None = "en",
        video: Path | None = None) -> pd.DataFrame:
    d = out_dir(cfg)
    if video is not None:
        items = [(Path(video).stem, Path(video))]
    else:
        man = pd.read_csv(require(cfg.step_dir("s1", False) / "manifest.csv", "s1"), dtype={"speaker_id": str})
        if clip:
            wanted = [c.strip() for c in str(clip).split(",") if c.strip()]
            missing = sorted(set(wanted) - set(man["clip_id"]))
            if missing:
                raise PipelineError(f"Not in the S1 manifest: {missing[:5]}")
            man = man[man["clip_id"].isin(wanted)]
        items = [(r["clip_id"], cfg.data_root / r["video_path"]) for _, r in man.iterrows()]
    LOG.info("Loading Whisper model '%s' (downloaded once on first use)", model_size)
    model = load_model(model_size)
    with tempfile.TemporaryDirectory() as tmp:
        for i, (cid, vid) in enumerate(items, 1):
            wav = _wav_for(cfg, cid, vid, Path(tmp))
            res = transcribe_file(model, wav, language)
            res.update({"clip_id": cid, "model": f"faster-whisper {model_size}", "created_utc": utc_now()})
            write_outputs(d, cid, res)
            n_words = sum(len(s["words"]) for s in res["segments"])
            LOG.info("  transcript %d / %d  %s  (%d words)", i, len(items), cid, n_words)
    rows = []
    for j in sorted(d.glob("*.json")):
        try:
            r = pd.read_json(j, typ="series")
        except ValueError:
            continue
        rows.append({"clip_id": j.stem, "model": r.get("model"), "language": r.get("language"),
                     "n_words": sum(len(s.get("words", [])) for s in r.get("segments", [])),
                     "duration_s": r.get("duration_s"),
                     "text": " ".join(s["text"] for s in r.get("segments", []))})
    idx = pd.DataFrame(rows)
    idx.to_csv(d / "transcripts.csv", index=False)
    LOG.info("Transcripts written to %s", d)
    return idx
