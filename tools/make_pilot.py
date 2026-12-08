#!/usr/bin/env python
"""Make a small MU3D PILOT subset to try the whole pipeline (S1-S9) quickly.

It copies every clip of a few speakers, balanced over the four race x sex groups, from your
MU3D folder into data/MU3D_pilot, and writes configs/mu3d_pilot.yaml: a copy of your
configs/mu3d.yaml (same OpenFace settings, c, g, versions) with its own dataset name, so the
pilot's outputs go to outputs/MU3D_pilot and never mix with the real MU3D run.

  python tools/make_pilot.py                    # 4 speakers = 16 clips (the minimum)
  python tools/make_pilot.py --speakers 8       # 8 speakers = 32 clips
  python tools/make_pilot.py --src "C:/path/to/MU3D/Videos"

Pilot numbers are NOT thesis results: with a handful of speakers the MCC/AUC over ten
halvings is extremely noisy. Use the pilot to check that every step runs and to time it.
The copies stay on this computer (MU3D licence: no redistribution).
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard.core import set_yaml_value  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "mu3d.yaml"), help="the full MU3D config to copy")
    ap.add_argument("--src", help="folder with the MU3D videos (default: dataset.root of --config)")
    ap.add_argument("--speakers", type=int, default=4, help="number of speakers (>= 4; 4 clips each)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.speakers < 4:
        sys.exit("At least 4 speakers are needed: two halves of 2, and 2 inner folds inside each training half.")

    src_cfg = Path(a.config)
    cfg = yaml.safe_load(src_cfg.read_text(encoding="utf-8"))
    ds = cfg["dataset"]
    src = Path(a.src) if a.src else (src_cfg.parent / ds["root"]).resolve()
    if not src.is_dir():
        sys.exit(f"Video folder not found: {src}\nGive it with --src, or set it in the dashboard's Data page first.")
    pat = re.compile(ds["adapter_options"]["pattern"])
    exts = {e.lower() for e in ds.get("extensions", [".wmv", ".mp4"])}
    by_spk: dict[str, list[Path]] = {}
    for f in sorted(src.rglob("*")):
        if f.suffix.lower() in exts and (m := pat.match(f.stem)):
            spk = m.group("race").upper() + m.group("sex").upper() + m.group("target")
            by_spk.setdefault(spk, []).append(f)
    full = {s: fs for s, fs in by_spk.items() if len(fs) == 4}   # speakers with all 4 clips (2 lies, 2 truths)
    if len(full) < a.speakers:
        sys.exit(f"Only {len(full)} speaker(s) with all 4 clips in {src} (found {len(by_spk)} speakers in total); "
                 f"{a.speakers} needed. Add more videos or use --speakers {max(4, len(full))}.")

    # round-robin over race x sex groups, in a seeded random order inside each group
    import random
    rng = random.Random(a.seed)
    groups: dict[str, list[str]] = {}
    for s in sorted(full):
        groups.setdefault(s[:2], []).append(s)
    for g in groups.values():
        rng.shuffle(g)
    chosen: list[str] = []
    while len(chosen) < a.speakers:
        for g in sorted(groups):
            if groups[g] and len(chosen) < a.speakers:
                chosen.append(groups[g].pop())

    dst = ROOT / "data" / "MU3D_pilot"
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.iterdir():
        if old.is_file() and old.suffix.lower() in exts:
            old.unlink()
    for s in sorted(chosen):
        for f in full[s]:
            shutil.copy2(f, dst / f.name)

    out_cfg = ROOT / "configs" / "mu3d_pilot.yaml"
    text = src_cfg.read_text(encoding="utf-8")
    text = ("# PILOT subset of MU3D made by tools/make_pilot.py: for checking that every step runs.\n"
            "# Its numbers are not thesis results.\n") + text
    out_cfg.write_text(text, encoding="utf-8")
    for key, val in [("dataset.name", "MU3D_pilot"), ("dataset.role", "pilot"),
                     ("dataset.root", "../data/MU3D_pilot"), ("dataset.expected.n_clips", 4 * len(chosen)),
                     ("dataset.expected.n_speakers", len(chosen)), ("dataset.expected.n_lie", 2 * len(chosen)),
                     ("dataset.expected.n_truth", 2 * len(chosen)), ("tuning.inner_folds", 2)]:
        set_yaml_value(out_cfg, key, val)
    print(f"Pilot: {len(chosen)} speakers, {4 * len(chosen)} clips -> {dst}")
    print("  speakers:", ", ".join(sorted(chosen)))
    print(f"Config written to {out_cfg.relative_to(ROOT)} (outputs go to outputs/MU3D_pilot)")


if __name__ == "__main__":
    main()
