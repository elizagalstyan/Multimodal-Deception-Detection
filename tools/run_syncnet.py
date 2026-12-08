#!/usr/bin/env python
"""Recording-level audio-lip offset check (rule R3, A8 Table 2) with SyncNet.

Uses the public syncnet_python implementation of Chung & Zisserman (2017):
    git clone https://github.com/joonson/syncnet_python
    cd syncnet_python && pip install -r requirements.txt && sh download_model.sh

For every clip in the S1 manifest this script runs, inside the syncnet_python folder,
    python run_pipeline.py --videofile <clip> --reference <clip_id> --data_dir <work>
    python run_syncnet.py  --videofile <clip> --reference <clip_id> --data_dir <work>
and parses the "AV offset" and "Confidence" lines that run_syncnet.py prints for each face
track. If several tracks are found, the track with the highest confidence is kept.
The offset is in SyncNet frames (syncnet_python works at 25 fps); S6 converts it to 30 fps
frames using screening.sync_check.syncnet_fps.

Usage
  python tools/run_syncnet.py --config configs/mu3d.yaml --syncnet-dir ../syncnet_python
Then set screening.sync_check.method: syncnet in the config and run `s6 --mode apply`.

Check the parsed values for two or three clips by hand on first use: the parser relies on
the printed format of the current syncnet_python release.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase1.common import load_config  # noqa: E402

OFF = re.compile(r"AV offset:\s*(-?\d+)")
CONF = re.compile(r"Confidence:\s*(-?[\d.]+)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--syncnet-dir", required=True, help="folder of the syncnet_python clone")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    cfg = load_config(a.config)
    sdir = Path(a.syncnet_dir).resolve()
    man = pd.read_csv(cfg.out_root / "S1_manifest" / "manifest.csv", dtype={"speaker_id": str})
    work = cfg.out_root / "_syncnet_work"
    work.mkdir(parents=True, exist_ok=True)
    out_csv = cfg.resolve(cfg["screening"]["sync_check"]["results_csv"])
    done = pd.read_csv(out_csv, dtype={"clip_id": str}) if out_csv.exists() else pd.DataFrame(columns=["clip_id"])
    rows = done.to_dict("records")
    for i, r in man.iterrows():
        if r["clip_id"] in set(done["clip_id"]):
            continue
        video = str(cfg.data_root / r["video_path"])
        args = ["--videofile", video, "--reference", r["clip_id"], "--data_dir", str(work)]
        p1 = subprocess.run([a.python, "run_pipeline.py", *args], cwd=sdir, capture_output=True, text=True)
        p2 = subprocess.run([a.python, "run_syncnet.py", *args], cwd=sdir, capture_output=True, text=True)
        offs = [int(x) for x in OFF.findall(p2.stdout)]
        confs = [float(x) for x in CONF.findall(p2.stdout)]
        if offs and len(offs) == len(confs):
            k = max(range(len(confs)), key=confs.__getitem__)
            rows.append({"clip_id": r["clip_id"], "av_offset": offs[k], "confidence": confs[k],
                         "n_tracks": len(offs), "error": ""})
        else:
            err = (p1.stderr + p2.stderr).strip()[-200:] or "no face track found"
            rows.append({"clip_id": r["clip_id"], "av_offset": None, "confidence": None, "n_tracks": 0,
                         "error": err})
        pd.DataFrame(rows).to_csv(out_csv, index=False)     # saved after every clip (resumable)
        print(f"[{i + 1}/{len(man)}] {r['clip_id']}: {rows[-1]['av_offset']} (conf {rows[-1]['confidence']})")
    df = pd.DataFrame(rows)
    print(f"Wrote {out_csv}: {int(df['av_offset'].notna().sum())} clips with an offset, "
          f"{int(df['av_offset'].isna().sum())} without. S6 excludes and logs clips without a result "
          "as 'R3_offset_unavailable'; delete their rows to retry them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
