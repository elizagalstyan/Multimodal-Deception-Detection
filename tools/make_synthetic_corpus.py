#!/usr/bin/env python
"""Create a small SYNTHETIC corpus to test the pipeline end to end (smoke test).

Nothing produced here is data about deception. Videos are ffmpeg test patterns with synthetic
tones, and the "OpenFace" CSVs are random AU series with a weak artificial label signal added
so that one can see the classifiers learn something. Use it only to check that every step
runs on your machine before the real corpus arrives.

  python tools/make_synthetic_corpus.py            # writes data/SYNTH and configs/synthetic.yaml
  python run.py --config configs/synthetic.yaml extract
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AU = ["AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r", "AU09_r", "AU10_r", "AU12_r", "AU14_r",
      "AU15_r", "AU17_r", "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU45_r"]


def template_landmarks(cx: float, cy: float, w: float) -> np.ndarray:
    """A schematic 68-point face (iBUG order) centred at (cx, cy), width w. Synthetic only:
    it lets the dashboard's frame viewer be tested; it does not follow anything in the video."""
    h = w * 1.25
    pts = []
    for a in np.linspace(np.pi * 1.0, 0.0, 17):                       # 0-16 jaw
        pts.append((cx - np.cos(a) * w / 2, cy + np.sin(a) * h * 0.45 - h * 0.05))
    for side in (-1, 1):                                               # 17-21, 22-26 brows
        xs = np.linspace(0.38, 0.06, 5) if side < 0 else np.linspace(0.06, 0.38, 5)
        for x in xs:
            pts.append((cx + side * x * w, cy - h * 0.28 - 0.04 * h * np.sin(np.pi * (x - 0.06) / 0.32)))
    for k in range(4):                                                 # 27-30 nose bridge
        pts.append((cx, cy - h * 0.2 + k * h * 0.07))
    for x in (-0.09, -0.045, 0, 0.045, 0.09):                         # 31-35 nostrils
        pts.append((cx + x * w, cy + h * 0.07 + (0.015 * h if x == 0 else 0)))
    for side in (-1, 1):                                               # 36-41, 42-47 eyes
        ex = cx + side * 0.2 * w
        for a in np.linspace(0, 2 * np.pi, 7)[:-1]:
            aa = np.pi - a if side < 0 else a
            pts.append((ex + np.cos(aa) * w * 0.09, cy - h * 0.16 - np.sin(a) * h * 0.035))
    my = cy + h * 0.2                                                  # 48-59 outer lip
    for a in np.linspace(np.pi, -np.pi, 13)[:-1]:
        pts.append((cx + np.cos(a) * w * 0.2, my - np.sin(a) * h * 0.06))
    for a in np.linspace(np.pi, -np.pi, 9)[:-1]:                       # 60-67 inner lip
        pts.append((cx + np.cos(a) * w * 0.13, my - np.sin(a) * h * 0.02))
    return np.array(pts)


def main(n_speakers: int = 12, seconds: float = 8.0, fps: int = 30) -> None:
    rng = np.random.default_rng(7)
    vid_dir = ROOT / "data" / "SYNTH" / "videos"
    of_dir = ROOT / "data" / "SYNTH" / "openface_precomputed"
    vid_dir.mkdir(parents=True, exist_ok=True)
    of_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    groups = ["BF", "BM", "WF", "WM"]          # MU3D-style names so the real MU3D pattern parses them
    for s in range(1, n_speakers + 1):
        spk = f"{groups[(s - 1) % 4]}{s:03d}"
        for v, (val, ver) in enumerate([("P", "T"), ("P", "L"), ("N", "T"), ("N", "L")], start=1):
            cid = f"{spk}_{v}{val}{ver}"
            lie = ver == "L"
            f0 = 120 + 10 * s + (25 if lie else 0)          # synthetic pitch difference
            path = vid_dir / f"{cid}.mp4"
            if not path.exists():
                audio = (f"aevalsrc='0.5*sin(2*PI*{f0}*t)*(0.6+0.4*sin(2*PI*3*t))"
                         f"*gt(sin(2*PI*0.7*t),-0.3)':s=16000:d={seconds}")
                cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                       "-f", "lavfi", "-i", f"testsrc=size=320x240:rate={fps}:duration={seconds}",
                       "-f", "lavfi", "-i", audio, "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                       "-c:a", "aac", str(path)]
                subprocess.run(cmd, check=True)
            n = int(seconds * fps)
            t = np.arange(n) / fps
            X = np.clip(rng.normal(0.4, 0.3, (n, len(AU))), 0, 5)
            X[:, AU.index("AU04_r")] += 0.35 if lie else 0.0       # synthetic label signal
            X[:, AU.index("AU25_r")] += 0.8 * (np.sin(2 * np.pi * 3 * t) > 0)
            conf = np.clip(rng.normal(0.93, 0.03, n), 0, 1)
            succ = np.ones(n, dtype=int)
            # sprinkle tracking failures: a few short gaps, and one clip with a long gap
            for _ in range(rng.integers(0, 4)):
                a = rng.integers(20, n - 20)
                conf[a:a + rng.integers(1, 6)] = 0.2
            if s == 3 and v == 2:
                succ[60:120] = 0                                 # 25% failed -> should be excluded
            df = pd.DataFrame({"frame": np.arange(1, n + 1), "face_id": 0, "timestamp": t,
                               "confidence": conf, "success": succ})
            for j, a in enumerate(AU):
                df[a] = X[:, j].round(2)
            for a in AU:
                df[a.replace("_r", "_c")] = (df[a] > 1).astype(int)
            base = template_landmarks(160, 118, 120)
            jitter = rng.normal(0, 0.6, (n, 1, 2)) + np.sin(2 * np.pi * 0.2 * t)[:, None, None] * np.array([4, 1])
            lm = np.repeat(base[None], n, axis=0) + jitter
            lm[:, 17:27, 1] -= 3 * X[:, [AU.index("AU01_r")]]           # brows rise with AU01
            lm[:, [57, 58, 56, 65, 66, 67], 1] += 4 * X[:, [AU.index("AU25_r")]]  # lips part with AU25
            lmdf = pd.DataFrame({**{f"x_{k}": lm[:, k, 0].round(1) for k in range(68)},
                                 **{f"y_{k}": lm[:, k, 1].round(1) for k in range(68)}})
            df = pd.concat([df, lmdf], axis=1)
            df.columns = [c if c == "frame" else " " + c for c in df.columns]  # mimic OpenFace padding
            df.to_csv(of_dir / f"{cid}.csv", index=False)
            rows.append(cid)
    cfg = (ROOT / "configs" / "mu3d.yaml").read_text(encoding="utf-8")
    cfg = cfg.replace("# Phase 1 configuration: MU3D (confirmatory corpus, Assignment 8 Table 1)",
                      "# SYNTHETIC smoke-test configuration (generated by tools/make_synthetic_corpus.py).\n"
                      "# Results from this corpus mean nothing; they only show that the pipeline runs.")
    cfg = cfg.replace("name: MU3D", "name: SYNTH").replace("role: confirmatory", "role: pilot")
    cfg = cfg.replace("root: ../data/MU3D/Videos", "root: ../data/SYNTH/videos")
    cfg = cfg.replace("n_clips: 320", f"n_clips: {4 * n_speakers}").replace("n_speakers: 80", f"n_speakers: {n_speakers}")
    cfg = cfg.replace("n_lie: 160", f"n_lie: {2 * n_speakers}").replace("n_truth: 160", f"n_truth: {2 * n_speakers}")
    cfg = cfg.replace("mode: docker                     # local | docker | precomputed",
                      "mode: precomputed                # local | docker | precomputed")
    cfg = cfg.replace("precomputed_dir: null", "precomputed_dir: ../data/SYNTH/openface_precomputed")
    cfg = cfg.replace("confidence_threshold: null", "confidence_threshold: 0.8")
    cfg = cfg.replace("max_interp_gap: null", "max_interp_gap: 5")
    cfg = cfg.replace("n_configs: 20 ", "n_configs: 3  ")
    cfg = cfg.replace("flags: [-aus, -2Dfp, -pose]", "flags: [-aus]")
    cfg = cfg.replace("values: [20, 40, 60]", "values: [5, 10]")
    cfg = cfg.replace("../outputs/MU3D/syncnet_offsets.csv", "../outputs/SYNTH/syncnet_offsets.csv")
    (ROOT / "configs" / "synthetic.yaml").write_text(cfg, encoding="utf-8")
    print(f"Synthetic corpus: {len(rows)} clips from {n_speakers} speakers in {vid_dir.parent}")
    print("Config written to configs/synthetic.yaml")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
