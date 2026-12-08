#!/usr/bin/env python
"""Command-line entry point for the Phase 1 pipeline (Assignment 8, steps S1-S10).

Usage
  python run.py --config configs/mu3d.yaml s1
  python run.py --config configs/mu3d.yaml s6 --mode describe
  python run.py --config configs/mu3d.yaml extract          # S1-S5 in order
  python run.py --config configs/mu3d.yaml model            # S7-S9 in order

Steps
  s1  manifest + checksums          s6   quality screening (--mode describe|apply|visual)
  s2  file metadata (ffprobe)       s6b  assemble analysis-ready features
  s3  audio to WAV (ffmpeg)         s7   speaker-grouped 5x2 splits
  s4  OpenFace AUs                  s8   random-search tuning
  s5  openSMILE eGeMAPS             s9   train/test the four reference conditions + report
                                    s10  Gate A record (freeze the analysis plan)

Dashboard helpers (NOT protocol steps; never reported as results)
  demo_train                        train the single-video demo model on all retained clips
  predict --video FILE              extract + predict one video with the demo model
  transcribe [--clip ID] [--whisper-model small]   Whisper transcripts (local)
"""
from __future__ import annotations

import argparse
import sys
import time

from phase1.common import PipelineError, load_config, setup_logging


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="YAML config, e.g. configs/mu3d.yaml")
    ap.add_argument("step", choices=["s1", "s2", "s3", "s4", "s5", "s6", "s6b", "s7", "s8", "s9", "s10",
                                     "extract", "model", "demo_train", "predict", "transcribe"])
    ap.add_argument("--mode", default="describe", help="S6 only: describe | apply | visual")
    ap.add_argument("--render", action="store_true", help="S6 visual: also render OpenFace overlay videos")
    ap.add_argument("--overwrite", action="store_true", help="S3-S5: redo clips that already have output")
    ap.add_argument("--run", type=int, default=None, help="S8 only: tune a single run (0-9), e.g. to parallelise")
    ap.add_argument("--conditions", default=None,
                    help="S8/S9 only: comma-separated subset of au_only,audio_only,late_fusion,early_zero")
    ap.add_argument("--video", default=None, help="predict only: the video file")
    ap.add_argument("--out", default=None, help="predict only: working folder for this prediction")
    ap.add_argument("--clip", default=None, help="transcribe only: clip id(s), comma-separated (default: every clip)")
    ap.add_argument("--whisper-model", default="small", help="transcribe only: tiny|base|small|medium|large-v3")
    ap.add_argument("--language", default="en", help="transcribe only: language code, or 'auto'")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if a.conditions:
        cfg.setdefault("evaluation", {})["conditions"] = [c.strip() for c in a.conditions.split(",") if c.strip()]
    setup_logging(cfg, a.step if a.step != "s6" else f"s6_{a.mode}")
    from phase1 import (s1_manifest, s2_metadata, s3_audio, s4_openface, s5_egemaps, s6_screening,
                        s6b_features, s7_splits, s8_tuning, s9_train_eval, s10_gate_a)
    steps = {
        "s1": lambda: s1_manifest.run(cfg),
        "s2": lambda: s2_metadata.run(cfg),
        "s3": lambda: s3_audio.run(cfg, a.overwrite),
        "s4": lambda: s4_openface.run(cfg, a.overwrite),
        "s5": lambda: s5_egemaps.run(cfg, a.overwrite),
        "s6": lambda: s6_screening.run(cfg, a.mode, a.render),
        "s6b": lambda: s6b_features.run(cfg),
        "s7": lambda: s7_splits.run(cfg),
        "s8": lambda: s8_tuning.run(cfg, a.run),
        "s9": lambda: s9_train_eval.run(cfg),
        "s10": lambda: s10_gate_a.run(cfg),
        "demo_train": lambda: _demo_train(cfg),
        "predict": lambda: _predict(cfg, a),
        "transcribe": lambda: _transcribe(cfg, a),
    }
    seq = {"extract": ["s1", "s2", "s3", "s4", "s5"], "model": ["s7", "s8", "s9"]}.get(a.step, [a.step])
    t0 = time.time()
    try:
        for s in seq:
            steps[s]()
    except PipelineError as exc:
        print(f"\nSTOPPED: {exc}", file=sys.stderr)
        return 2
    print(f"\nDone ({', '.join(seq)}) in {time.time() - t0:.1f} s. Outputs: {cfg.out_root}")
    return 0


def _demo_train(cfg):
    from phase1 import demo_model
    demo_model.train(cfg)


def _predict(cfg, a):
    from pathlib import Path
    from phase1 import demo_model
    if not a.video:
        raise PipelineError("predict needs --video FILE")
    video = Path(a.video).resolve()
    work = Path(a.out) if a.out else cfg.out_root / "demo_predictions" / video.stem
    q = demo_model.extract_single(cfg, video, work, log=lambda m: print(m, flush=True))
    res = demo_model.predict(cfg, work)
    print(f"Quality: {q}")
    for c, p in res["probabilities"].items():
        print(f"  {c:<11} P(lie) = {p:.3f}")
    print(res["disclaimer"])


def _transcribe(cfg, a):
    from phase1 import transcribe
    from pathlib import Path
    transcribe.run(cfg, clip=a.clip, model_size=a.whisper_model, language=a.language,
                   video=Path(a.video) if a.video else None)


if __name__ == "__main__":
    sys.exit(main())
