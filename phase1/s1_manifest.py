"""S1 - Build the clip manifest and the SHA-256 checksum manifest.

Output (S1_manifest/):
  manifest.csv          one row per clip: clip_id, video_path, speaker_id, label (1 = lie,
                        0 = truth), label_name, plus any extra metadata (e.g. valence)
  checksums.sha256      SHA-256 of every video file, in `sha256sum` format
  s1_summary.json       counts (clips, speakers, per class), download date, and whether the
                        counts match the published corpus description

How clips get their speaker and label is set by `dataset.adapter` in the config:
  filename_regex   speaker / label / other fields parsed from the file name (MU3D)
  folder_labels    label taken from the parent folder name (Real-life Trial)
  metadata_csv     a CSV you prepare yourself with clip_id, video_path, speaker_id, label
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from .common import LIE, TRUTH, Config, PipelineError, sha256_file, utc_now, write_json

LOG = logging.getLogger("phase1")


def _find_files(root: Path, exts: list[str]) -> list[Path]:
    exts = {e.lower() for e in exts}
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not files:
        raise PipelineError(f"No media files with extensions {sorted(exts)} under {root}")
    return files


def _map_label(raw: str, mapping: dict) -> int | None:
    for key, val in mapping.items():
        if str(raw).strip().lower() == str(key).strip().lower():
            return LIE if str(val).lower() in ("1", "lie", "deceptive") else TRUTH
    return None


def adapter_filename_regex(cfg: Config) -> pd.DataFrame:
    a = cfg["dataset"]["adapter_options"]
    pattern = re.compile(a["pattern"])
    rows, unmatched = [], []
    for f in _find_files(cfg.data_root, cfg["dataset"]["extensions"]):
        m = pattern.search(f.stem)
        if not m:
            unmatched.append(f.name)
            continue
        g = m.groupdict()
        label = _map_label(g.get("veracity", ""), a["label_map"])
        rows.append({
            "clip_id": f.stem,
            "video_path": str(f.relative_to(cfg.data_root)),
            "speaker_id": "".join(g.get(k, "") for k in a["speaker_fields"]),
            "label": label,
            **{k: v for k, v in g.items() if k not in ("veracity",)},
        })
    if unmatched:
        LOG.warning("%d files did not match the filename pattern and were skipped, e.g. %s",
                    len(unmatched), unmatched[:5])
    return pd.DataFrame(rows)


def adapter_folder_labels(cfg: Config) -> pd.DataFrame:
    a = cfg["dataset"]["adapter_options"]
    rows = []
    for f in _find_files(cfg.data_root, cfg["dataset"]["extensions"]):
        label = None
        for parent in f.relative_to(cfg.data_root).parents:
            label = _map_label(parent.name, a["label_map"]) if parent.name else None
            if label is not None:
                break
        rows.append({"clip_id": f.stem, "video_path": str(f.relative_to(cfg.data_root)),
                     "label": label})
    df = pd.DataFrame(rows)
    spk_csv = a.get("speaker_map_csv")
    if spk_csv:
        smap = pd.read_csv(cfg.resolve(spk_csv), dtype=str)
        df = df.merge(smap[["clip_id", "speaker_id"]], on="clip_id", how="left")
    else:
        LOG.warning("No speaker_map_csv given: each clip is treated as its own speaker. This is "
                    "acceptable only for pipeline checks (S1-S6), never for grouped evaluation.")
        df["speaker_id"] = df["clip_id"]
    return df


def adapter_metadata_csv(cfg: Config) -> pd.DataFrame:
    a = cfg["dataset"]["adapter_options"]
    df = pd.read_csv(cfg.resolve(a["csv"]), dtype=str)
    missing = {"clip_id", "video_path", "speaker_id", "label"} - set(df.columns)
    if missing:
        raise PipelineError(f"metadata CSV lacks columns {sorted(missing)}")
    df["label"] = [_map_label(v, a.get("label_map", {"1": 1, "0": 0})) for v in df["label"]]
    return df


ADAPTERS = {
    "filename_regex": adapter_filename_regex,
    "folder_labels": adapter_folder_labels,
    "metadata_csv": adapter_metadata_csv,
}


def run(cfg: Config) -> pd.DataFrame:
    out = cfg.step_dir("s1")
    adapter = cfg["dataset"]["adapter"]
    if adapter not in ADAPTERS:
        raise PipelineError(f"Unknown adapter '{adapter}'. Options: {sorted(ADAPTERS)}")
    df = ADAPTERS[adapter](cfg)
    if df.empty:
        raise PipelineError("The adapter found no clips. Check dataset.root and the adapter options.")
    if df["clip_id"].duplicated().any():
        dup = df.loc[df["clip_id"].duplicated(), "clip_id"].tolist()[:5]
        raise PipelineError(f"Duplicate clip_ids, e.g. {dup}. Clip names must be unique.")
    df["label_name"] = df["label"].map({LIE: "lie", TRUTH: "truth"})
    df["speaker_id"] = df["speaker_id"].astype(str)

    LOG.info("Computing SHA-256 checksums for %d files ...", len(df))
    df["sha256"] = [sha256_file(cfg.data_root / p) for p in df["video_path"]]
    df = df.sort_values("clip_id").reset_index(drop=True)
    df.to_csv(out / "manifest.csv", index=False)
    with open(out / "checksums.sha256", "w", encoding="utf-8") as fh:
        for _, r in df.iterrows():
            fh.write(f"{r['sha256']}  {r['video_path']}\n")

    counts = {
        "n_clips": int(len(df)),
        "n_speakers": int(df["speaker_id"].nunique()),
        "n_lie": int((df["label"] == LIE).sum()),
        "n_truth": int((df["label"] == TRUTH).sum()),
        "n_label_missing": int(df["label"].isna().sum()),
    }
    expected = cfg.get("dataset.expected", {}) or {}
    checks = {k: {"expected": v, "observed": counts.get(k), "match": counts.get(k) == v}
              for k, v in expected.items() if k in counts}
    summary = {"dataset": cfg.name, "created_utc": utc_now(),
               "download_date": cfg.get("dataset.download_date"),
               "source": cfg.get("dataset.source"), **counts, "checks_vs_publication": checks}
    write_json(summary, out / "s1_summary.json")

    LOG.info("Clips %(n_clips)d | speakers %(n_speakers)d | lie %(n_lie)d | truth %(n_truth)d | "
             "label missing %(n_label_missing)d", counts)
    for k, c in checks.items():
        (LOG.info if c["match"] else LOG.warning)(
            "Check %s: expected %s, observed %s%s", k, c["expected"], c["observed"],
            "" if c["match"] else "  <-- MISMATCH: report it, do not correct silently (A8, Sec. 4)")
    return df
