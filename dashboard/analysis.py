"""Read-only views of the pipeline outputs for the dashboard.

Everything here READS files written by run.py; nothing is computed that the pipeline does not
already produce, except (a) per-clip aggregation of the S9 out-of-sample predictions and
(b) the descriptive subgroup (race x sex) breakdown of those same predictions.
"""
from __future__ import annotations

import platform
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from phase1.common import STEP_DIRS, Config
from phase1.stats import metrics

from .core import (CONDITION_LABELS, ROOT, clean, code_hashes, df_records, group_label, read_csv, read_json,
                   sha256, step_path)

# --------------------------------------------------------------------------- step status
STEP_KEY_FILES = {
    "s1": "S1_manifest/manifest.csv", "s2": "S2_metadata/metadata.csv", "s3": "S3_audio/s3_status.csv",
    "s4": "S4_openface/s4_status.csv", "s5": "S5_egemaps/s5_status.csv",
    "s6_describe": "S6_screening/describe/threshold_table.csv",
    "s6_apply": "S6_screening/apply/retained_clips.csv", "s6_visual": "S6_screening/visual/visual_check_sample.csv",
    "s6b": "S6b_features/feature_index.csv", "s7": "S7_splits/runs.csv", "s8": "S8_tuning/selected_params.json",
    "s9": "S9_results/predictions.csv", "s10": "S10_gateA/analysis_plan_v2.json",
    "demo_train": "demo_model/meta.json",
}


def step_status(cfg: Config) -> dict:
    out = {}
    for k, rel in STEP_KEY_FILES.items():
        p = cfg.out_root / rel
        out[k] = {"done": p.exists(), "mtime": p.stat().st_mtime if p.exists() else None}
    for k, f in (("s3", "S3_audio/s3_status.csv"), ("s4", "S4_openface/s4_status.csv"),
                 ("s5", "S5_egemaps/s5_status.csv")):
        st = read_csv(cfg.out_root / f)
        if st is not None and "ok" in st:
            out[k].update({"ok": int(st["ok"].astype(bool).sum()), "failed": int((~st["ok"].astype(bool)).sum())})
    return out


def overview(cfg: Config) -> dict:
    s1 = read_json(step_path(cfg, "s1", "s1_summary.json"))
    s2 = read_json(step_path(cfg, "s2", "s2_summary.json"))
    s6 = read_json(step_path(cfg, "s6", "apply", "s6_summary.json"))
    desc = read_csv(step_path(cfg, "s9", "phase1_descriptives.csv"))
    return clean({"dataset": cfg.name, "role": cfg.get("dataset.role"), "config": cfg.path.name,
                  "out_root": str(cfg.out_root), "steps": step_status(cfg), "s1": s1, "s2": s2, "s6": s6,
                  "descriptives": df_records(desc.rename(columns={desc.columns[0]: "condition"})) if desc is not None else [],
                  "gate_a": gate_a(cfg)["summary"]})


# --------------------------------------------------------------------------- environment
def _which(name: str) -> str | None:
    return shutil.which(name)


def environment(cfg: Config) -> dict:
    res = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()}
    res["ffmpeg"] = bool(_which("ffmpeg"))
    res["ffprobe"] = bool(_which("ffprobe"))
    import importlib.metadata as md
    import importlib.util as iu
    dists = {"opensmile": "opensmile", "torch": "torch", "faster_whisper": "faster-whisper",
             "cv2": "opencv-python-headless", "docx": "python-docx"}
    for mod, dist in dists.items():          # checked without importing (importing torch is slow)
        if iu.find_spec(mod) is None:
            res[mod] = None
            continue
        try:
            res[mod] = md.version(dist)
        except md.PackageNotFoundError:
            res[mod] = "installed"
    of = cfg.get("openface", {}) or {}
    mode = of.get("mode")
    res["openface_mode"] = mode
    if mode == "docker":
        d = _which("docker")
        res["docker"] = bool(d)
        if d:
            try:
                r = subprocess.run(["docker", "image", "inspect", of.get("docker_image", "")],
                                   capture_output=True, text=True, timeout=20)
                res["docker_running"] = r.returncode == 0 or "No such image" in (r.stderr or "")
                res["docker_image_present"] = r.returncode == 0
                if r.returncode != 0 and "No such image" not in (r.stderr or ""):
                    res["docker_running"] = False
                    res["docker_message"] = (r.stderr or "").strip()[:200]
            except Exception as exc:  # noqa: BLE001
                res["docker_running"] = False
                res["docker_message"] = str(exc)
    elif mode == "local":
        b = cfg.resolve(of.get("binary", ""))
        res["openface_binary"] = str(b)
        res["openface_binary_exists"] = b.exists()
    elif mode == "precomputed":
        d = of.get("precomputed_dir")
        res["precomputed_dir_exists"] = bool(d) and cfg.resolve(d).exists()
    return res


# --------------------------------------------------------------------------- data
def scan_data(cfg: Config) -> dict:
    root = cfg.data_root
    exts = {e.lower() for e in cfg.get("dataset.extensions", [])}
    a = cfg.get("dataset.adapter_options", {}) or {}
    pat = re.compile(a["pattern"]) if cfg.get("dataset.adapter") == "filename_regex" and a.get("pattern") else None
    files, unmatched = [], []
    if root.exists():
        for f in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts):
            row = {"name": f.name, "rel": str(f.relative_to(root)), "size_mb": round(f.stat().st_size / 1e6, 2)}
            if pat:
                m = pat.search(f.stem)
                if not m:
                    unmatched.append(f.name)
                    row["parsed"] = False
                else:
                    g = m.groupdict()
                    lab = None
                    for k, v in (a.get("label_map") or {}).items():
                        if str(g.get("veracity", "")).lower() == str(k).lower():
                            lab = "lie" if str(v).lower() in ("1", "lie", "deceptive") else "truth"
                    row.update({"parsed": True, "label": lab,
                                "speaker_id": "".join(g.get(k, "") for k in a.get("speaker_fields", [])),
                                "race": group_label("race", g.get("race")), "sex": group_label("sex", g.get("sex")),
                                "valence": g.get("valence")})
            files.append(row)
    df = pd.DataFrame(files)
    counts = {}
    if not df.empty and "label" in df:
        p = df[df["parsed"]]
        counts = {"n_clips": int(len(p)), "n_speakers": int(p["speaker_id"].nunique()),
                  "n_lie": int((p["label"] == "lie").sum()), "n_truth": int((p["label"] == "truth").sum())}
        grp = p.groupby(["race", "sex"]).agg(clips=("name", "size"), speakers=("speaker_id", "nunique"),
                                             lies=("label", lambda s: int((s == "lie").sum()))).reset_index()
        counts["by_group"] = df_records(grp)
    exp = cfg.get("dataset.expected", {}) or {}
    return clean({"root": str(root), "root_exists": root.exists(), "extensions": sorted(exts),
                  "pattern": a.get("pattern"), "files": files, "unmatched": unmatched, "counts": counts,
                  "expected": exp,
                  "settings": {"download_date": cfg.get("dataset.download_date"),
                               "openface_mode": cfg.get("openface.mode"), "openface_binary": cfg.get("openface.binary"),
                               "docker_image": cfg.get("openface.docker_image"),
                               "docker_platform": cfg.get("openface.docker_platform"),
                               "precomputed_dir": cfg.get("openface.precomputed_dir"),
                               "openface_flags": cfg.get("openface.flags"),
                               "tool_versions": cfg.get("tool_versions", {}),
                               "sample_rate": cfg.get("audio.sample_rate"),
                               "allow_classification": cfg.get("dataset.allow_classification")}})


def manifest(cfg: Config) -> pd.DataFrame | None:
    return read_csv(step_path(cfg, "s1", "manifest.csv"), dtype={"speaker_id": str, "target": str})


# --------------------------------------------------------------------------- results
def _with_groups(cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
    man = manifest(cfg)
    if man is None:
        return df
    cols = [c for c in ("race", "sex", "valence") if c in man.columns]
    out = df.merge(man[["clip_id", *cols]], on="clip_id", how="left")
    for c in ("race", "sex"):
        if c in out:
            out[c] = out[c].map(lambda v, c=c: group_label(c, v))
    return out


def clip_predictions(cfg: Config) -> pd.DataFrame | None:
    """One row per clip x condition: the clip's out-of-sample predictions in S9 (each clip is in the
    test half of 5 of the 10 runs) aggregated as mean P(lie) and the share of runs it was correct."""
    pr = read_csv(step_path(cfg, "s9", "predictions.csv"), dtype={"speaker_id": str})
    if pr is None:
        return None
    pr["correct"] = (pr["pred"] == pr["label"]).astype(int)
    g = pr.groupby(["clip_id", "speaker_id", "condition", "label"]).agg(
        mean_prob=("prob", "mean"), sd_prob=("prob", "std"), n_test_runs=("prob", "size"),
        n_pred_lie=("pred", "sum"), share_correct=("correct", "mean")).reset_index()
    thr = float(cfg.get("evaluation.threshold", 0.5))
    g["majority_pred"] = np.where(g["n_pred_lie"] * 2 > g["n_test_runs"], 1,
                                  np.where(g["n_pred_lie"] * 2 < g["n_test_runs"], 0,
                                           (g["mean_prob"] >= thr).astype(int)))
    return _with_groups(cfg, g)


def results(cfg: Config) -> dict:
    d = step_path(cfg, "s9")
    desc = read_csv(d / "phase1_descriptives.csv")
    if desc is not None:
        desc = desc.rename(columns={desc.columns[0]: "condition"})
    mt = read_csv(d / "metrics_by_run.csv")
    pooled = read_csv(d / "pooled_confusion.csv")
    if pooled is not None:
        pooled = pooled.rename(columns={pooled.columns[0]: "condition"})
    cp = clip_predictions(cfg)
    report = (d / "phase1_report.md").read_text(encoding="utf-8") if (d / "phase1_report.md").exists() else None
    conds = list(desc["condition"]) if desc is not None else []
    return clean({"available": desc is not None, "conditions": conds, "labels": CONDITION_LABELS,
                  "descriptives": df_records(desc), "metrics_by_run": df_records(mt), "pooled": df_records(pooled),
                  "clips": df_records(cp), "sensitivity": read_json(d / "sensitivity_statement.json"),
                  "timing": read_json(d / "timing.json"), "report_md": report,
                  "failures": df_records(read_csv(d / "failures.csv")),
                  "split_balance": df_records(read_csv(step_path(cfg, "s7", "split_balance.csv"))),
                  "mtime": (d / "predictions.csv").stat().st_mtime if (d / "predictions.csv").exists() else None})


# --------------------------------------------------------------------------- fairness
def _group_metrics(sub: pd.DataFrame, thr: float) -> dict:
    y, p = sub["label"].to_numpy(), sub["prob"].to_numpy()
    pred = (p >= thr).astype(int)
    m = metrics(y, p, thr) if len(np.unique(y)) > 1 else None
    n_lie, n_truth = int((y == 1).sum()), int((y == 0).sum())
    return {"n": int(len(y)), "accuracy": float((pred == y).mean()),
            "mcc": m["mcc"] if m else None, "auc": m["auc"] if m else None,
            "tpr_lie": float(((pred == 1) & (y == 1)).sum() / n_lie) if n_lie else None,
            "tnr_truth": float(((pred == 0) & (y == 0)).sum() / n_truth) if n_truth else None,
            "share_pred_lie": float(pred.mean())}


def fairness(cfg: Config) -> dict:
    pr = read_csv(step_path(cfg, "s9", "predictions.csv"), dtype={"speaker_id": str})
    if pr is None:
        return {"available": False}
    pr = _with_groups(cfg, pr)
    if "race" not in pr or "sex" not in pr:
        return {"available": False, "reason": "The manifest has no race/sex fields for this corpus."}
    pr["race_sex"] = pr["race"] + " " + pr["sex"].str.lower()
    thr = float(cfg.get("evaluation.threshold", 0.5))
    rows = []
    for gf in ("race", "sex", "race_sex"):
        for (cond, grp, rid), sub in pr.groupby(["condition", gf, "run_id"]):
            rows.append({"grouping": gf, "group": grp, "condition": cond, "run_id": rid, **_group_metrics(sub, thr)})
    per_run = pd.DataFrame(rows)
    agg = []
    for (gf, grp, cond), sub in per_run.groupby(["grouping", "group", "condition"]):
        r = {"grouping": gf, "group": grp, "condition": cond, "n_runs": int(len(sub)),
             "clips_per_run": float(sub["n"].mean()),
             "n_speakers": int(pr.loc[(pr[gf] == grp) & (pr["condition"] == cond), "speaker_id"].nunique())}
        for k in ("mcc", "accuracy", "auc", "tpr_lie", "tnr_truth", "share_pred_lie"):
            v = sub[k].dropna()
            r[f"{k}_mean"] = float(v.mean()) if len(v) else None
            r[f"{k}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else None
        agg.append(r)
    # exclusions per group (screening)
    sc = read_csv(step_path(cfg, "s6", "apply", "screening_by_clip.csv"), dtype={"speaker_id": str})
    excl = []
    if sc is not None:
        sc = _with_groups(cfg, sc)
        if "race" in sc:
            sc["race_sex"] = sc["race"] + " " + sc["sex"].str.lower()
            for gf in ("race", "sex", "race_sex"):
                for grp, sub in sc.groupby(gf):
                    excl.append({"grouping": gf, "group": grp, "clips": int(len(sub)),
                                 "excluded": int(sub["excluded"].astype(bool).sum())})
    return clean({"available": True, "summary": df_records(pd.DataFrame(agg)), "exclusions": excl,
                  "note": "Descriptive only. Each subgroup holds a fraction of the test half of each run, so "
                          "the run-to-run SD is large; Phase 1 tests no subgroup hypothesis."})


# --------------------------------------------------------------------------- screening
def screening(cfg: Config) -> dict:
    d = step_path(cfg, "s6")
    q = read_csv(d / "describe" / "tracking_quality_by_clip.csv")
    gaps = read_csv(d / "describe" / "gap_lengths.csv")
    gap_hist = []
    if gaps is not None and not gaps.empty:
        bins = [1, 2, 3, 4, 6, 11, 16, 31, 61, 10 ** 9]
        labels = ["1", "2", "3", "4-5", "6-10", "11-15", "16-30", "31-60", ">60"]
        for c, sub in gaps.groupby("c"):
            h = pd.cut(sub["gap_length"], bins=bins, right=False, labels=labels).value_counts().reindex(labels)
            gap_hist.append({"c": c, "counts": [int(x) for x in h.fillna(0)]})
        gap_hist = {"labels": labels, "series": gap_hist}
    sc = read_csv(d / "apply" / "screening_by_clip.csv", dtype={"speaker_id": str})
    by_class = read_csv(d / "apply" / "exclusions_by_class.csv")
    by_spk = read_csv(d / "apply" / "exclusions_by_speaker.csv", dtype={"speaker_id": str})
    vis = read_csv(d / "visual" / "visual_check_sample.csv", dtype={"speaker_id": str})
    if vis is not None:
        vis = vis.fillna("")
    return clean({"c": cfg.get("screening.confidence_threshold"), "g": cfg.get("screening.max_interp_gap"),
                  "candidate_c": cfg.get("screening.candidate_confidence"),
                  "candidate_g": cfg.get("screening.candidate_gaps"),
                  "max_failed_fraction": cfg.get("screening.max_failed_fraction"),
                  "sync_method": cfg.get("screening.sync_check.method"),
                  "threshold_table": df_records(read_csv(d / "describe" / "threshold_table.csv")),
                  "quality": df_records(q[["clip_id", "n_frames", "success_rate", "conf_mean", "conf_median"]]) if q is not None else [],
                  "gap_hist": gap_hist or None,
                  "summary": read_json(d / "apply" / "s6_summary.json"),
                  "by_clip": df_records(sc), "by_class": df_records(by_class.rename(columns={by_class.columns[0]: "class"}) if by_class is not None else None),
                  "speakers_lost": df_records(by_spk[by_spk["retained"] == 0]) if by_spk is not None else [],
                  "visual": df_records(vis)})


def save_visual(cfg: Config, answers: list[dict]) -> None:
    p = step_path(cfg, "s6", "visual", "visual_check_sample.csv")
    vis = pd.read_csv(p, dtype=str).fillna("")
    col = next(c for c in vis.columns if c.startswith("tracking_follows"))
    amap = {a["clip_id"]: a for a in answers}
    for i, r in vis.iterrows():
        if r["clip_id"] in amap:
            vis.at[i, col] = amap[r["clip_id"]].get("answer", "")
            vis.at[i, "notes"] = amap[r["clip_id"]].get("notes", "")
    vis.to_csv(p, index=False)


# --------------------------------------------------------------------------- speakers
def speakers(cfg: Config) -> dict:
    man = manifest(cfg)
    if man is None:
        return {"available": False}
    man = _with_groups(cfg, man[["clip_id", "speaker_id", "label", "video_path"]])
    s4 = read_csv(step_path(cfg, "s4", "s4_status.csv"))
    sc = read_csv(step_path(cfg, "s6", "apply", "screening_by_clip.csv"), dtype={"speaker_id": str})
    cp = clip_predictions(cfg)
    df = man
    if s4 is not None and "success_rate" in s4:
        df = df.merge(s4[["clip_id", "ok", "success_rate", "mean_confidence"]].rename(columns={"ok": "openface_ok"}),
                      on="clip_id", how="left")
    if sc is not None:
        df = df.merge(sc[["clip_id", "excluded", "reasons", "failed_frac_after_interp", "voiced_proportion"]],
                      on="clip_id", how="left")
    preds = {}
    if cp is not None:
        for _, r in cp.iterrows():
            preds.setdefault(r["clip_id"], {})[r["condition"]] = {
                "mean_prob": r["mean_prob"], "majority_pred": int(r["majority_pred"]),
                "share_correct": r["share_correct"], "n_test_runs": int(r["n_test_runs"])}
    clips = df_records(df)
    for c in clips:
        c["predictions"] = clean(preds.get(c["clip_id"], {}))
    spk = {}
    for c in clips:
        s = spk.setdefault(c["speaker_id"], {"speaker_id": c["speaker_id"], "race": c.get("race"),
                                             "sex": c.get("sex"), "clips": []})
        s["clips"].append(c)
    for s in spk.values():
        s["n_excluded"] = sum(1 for c in s["clips"] if c.get("excluded") in (True, "True"))
        accs = [p["share_correct"] for c in s["clips"] for k, p in c["predictions"].items() if p["share_correct"] is not None]
        s["mean_share_correct"] = float(np.mean(accs)) if accs else None
    return {"available": True, "speakers": sorted(spk.values(), key=lambda s: s["speaker_id"])}


# --------------------------------------------------------------------------- Gate A
def gate_a(cfg: Config) -> dict:
    tv = cfg.get("tool_versions", {}) or {}
    s1 = read_json(step_path(cfg, "s1", "s1_summary.json"))
    vis = read_csv(step_path(cfg, "s6", "visual", "visual_check_sample.csv"), dtype=str)
    vis_done = None
    if vis is not None:
        col = next((c for c in vis.columns if c.startswith("tracking_follows")), None)
        vis_done = int(vis[col].fillna("").str.strip().ne("").sum()) if col else 0
    checks = [
        {"id": "role", "label": "Dataset role is confirmatory", "ok": cfg.get("dataset.role") == "confirmatory",
         "detail": cfg.get("dataset.role")},
        {"id": "download_date", "label": "Download date recorded", "ok": bool(cfg.get("dataset.download_date")),
         "detail": cfg.get("dataset.download_date")},
        {"id": "counts", "label": "S1 counts match the published corpus",
         "ok": bool(s1) and all(v.get("match") for v in s1.get("checks_vs_publication", {}).values()),
         "detail": "S1 not run" if not s1 else ", ".join(f"{k} {v['observed']}/{v['expected']}"
                                                          for k, v in s1.get("checks_vs_publication", {}).items())},
        {"id": "tool_versions", "label": "Tool versions filled in",
         "ok": all(v and "fill in" not in str(v) for v in tv.values()), "detail": ", ".join(f"{k}: {v}" for k, v in tv.items())},
        {"id": "c", "label": "Confidence threshold c chosen (label-blind)",
         "ok": cfg.get("screening.confidence_threshold") is not None, "detail": cfg.get("screening.confidence_threshold")},
        {"id": "g", "label": "Interpolation gap g chosen (label-blind)",
         "ok": cfg.get("screening.max_interp_gap") is not None, "detail": cfg.get("screening.max_interp_gap")},
        {"id": "r3", "label": "R3 SyncNet offset check applied",
         "ok": cfg.get("screening.sync_check.method") == "syncnet",
         "detail": "not applied: logged as a protocol deviation" if cfg.get("screening.sync_check.method") != "syncnet" else "syncnet"},
        {"id": "visual", "label": "Visual tracking check filled in",
         "ok": vis is not None and vis_done == len(vis), "detail": f"{vis_done}/{len(vis)} answered" if vis is not None else "S6 visual not run"},
        {"id": "s9", "label": "Phase 1 results (S9) exist",
         "ok": step_path(cfg, "s9", "predictions.csv").exists(), "detail": ""},
    ]
    rec_p = step_path(cfg, "s10", "analysis_plan_v2.json")
    rec = read_json(rec_p)
    integrity = None
    if rec:
        cur = code_hashes()
        changed = [k for k, v in rec.get("code_sha256", {}).items() if cur.get(k) != v]
        added = [k for k in cur if k not in rec.get("code_sha256", {})]
        cfg_changed = rec.get("config_sha256") != sha256(cfg.path)
        integrity = {"frozen_utc": rec.get("created_utc"), "config_changed": cfg_changed,
                     "code_changed": changed, "code_added": added,
                     "intact": not cfg_changed and not changed,
                     "deviations": rec.get("deviations", [])}
    n_ok = sum(1 for c in checks if c["ok"])
    state = "frozen" if rec else ("ready" if n_ok == len(checks) else "open")
    if rec and integrity and not integrity["intact"]:
        state = "modified"
    return clean({"checks": checks, "record": bool(rec), "integrity": integrity,
                  "record_md": (rec_p.with_suffix(".md").read_text(encoding="utf-8") if rec else None),
                  "summary": {"state": state, "n_ok": n_ok, "n": len(checks)}})
