"""S10 - Gate A: freeze the analysis plan before any lag condition is run.

Writes a timestamped record of everything Phase 2 must keep fixed: the config (and its
SHA-256), the SHA-256 of every pipeline source file, software versions, the screening
thresholds c and g, the lag window, the tuning budget, the number of bootstrap resamples,
the exclusion counts, the sensitivity statement, and any protocol deviations. After this
record exists, these values are not changed; if one must change, write a dated amendment.

Output (S10_gateA/):
  analysis_plan_v2.json   machine-readable record
  analysis_plan_v2.md     the same, readable; upload it to OSF if you pre-register (optional)
"""
from __future__ import annotations

import logging
from pathlib import Path

from .common import Config, environment_record, read_json, sha256_file, utc_now, write_json

LOG = logging.getLogger("phase1")


def run(cfg: Config) -> dict:
    out = cfg.step_dir("s10")
    code_dir = Path(__file__).resolve().parent
    s6 = cfg.step_dir("s6", False) / "apply" / "s6_summary.json"
    s9 = cfg.step_dir("s9", False)
    rec = {
        "record": "Analysis plan v2 (Gate A, Assignment 8 step S10)",
        "created_utc": utc_now(),
        "dataset": cfg.name,
        "dataset_role": cfg.get("dataset.role"),
        "config_file": str(cfg.path),
        "config_sha256": sha256_file(cfg.path),
        "config": dict(cfg),
        "code_sha256": {p.name: sha256_file(p) for p in sorted(code_dir.glob("*.py"))},
        "environment": environment_record(),
        "tool_versions_declared": cfg.get("tool_versions", {}),
        "frozen_values": {
            "confidence_threshold_c": cfg.get("screening.confidence_threshold"),
            "interp_gap_g": cfg.get("screening.max_interp_gap"),
            "max_failed_fraction": cfg.get("screening.max_failed_fraction"),
            "trim_frames": cfg.get("screening.trim_frames"),
            "lag_window_frames": cfg.get("phase2.lag_window_frames", 15),
            "tuning_n_configs": cfg.get("tuning.n_configs"),
            "tuning_inner_folds": cfg.get("tuning.inner_folds"),
            "bootstrap_resamples": cfg.get("phase2.bootstrap_resamples", 2000),
            "alpha": cfg.get("evaluation.alpha", 0.05),
            "decision_threshold": cfg.get("evaluation.threshold", 0.5),
            "split_seeds": cfg.get("evaluation.split_seeds"),
            "srq1_criterion": cfg.get("phase2.srq1_criterion"),
        },
        "screening_summary": read_json(s6) if s6.exists() else "S6 not run",
        "sensitivity_statement": read_json(s9 / "sensitivity_statement.json")
        if (s9 / "sensitivity_statement.json").exists() else "S9 not run",
        "timing": read_json(s9 / "timing.json") if (s9 / "timing.json").exists() else "S9 not run",
    }
    deviations = list(rec["screening_summary"].get("deviations", [])) if isinstance(rec["screening_summary"], dict) else []
    if cfg.get("dataset.role") != "confirmatory":
        deviations.append(f"Dataset role is '{cfg.get('dataset.role')}', not 'confirmatory': this is a "
                          "PRACTICE record, not the Gate A record of the thesis.")
    rec["deviations"] = deviations
    write_json(rec, out / "analysis_plan_v2.json")

    fv = rec["frozen_values"]
    md = [f"# Analysis plan v2 (Gate A): {cfg.name}", "", f"Frozen on {rec['created_utc']} (UTC).", "",
          "## Values fixed for Phase 2", ""] + [f"- **{k}**: {v}" for k, v in fv.items()]
    if isinstance(rec["sensitivity_statement"], dict):
        md += ["", "## Sensitivity statement", "",
               f"Smallest detectable mean ΔMCC at α = {rec['sensitivity_statement']['alpha']}: "
               f"{rec['sensitivity_statement']['delta_min']:.3f}."]
    if isinstance(rec["screening_summary"], dict):
        s = rec["screening_summary"]
        md += ["", "## Screening", "", f"{s['n_clips']} clips, {s['n_excluded']} excluded, {s['n_retained']} "
               f"retained, {s['n_speakers_retained']} speakers retained."]
    md += ["", "## Deviations from the protocol", ""] + ([f"- {d}" for d in deviations] or ["- None."])
    md += ["", "## Integrity", "", f"- Config SHA-256: `{rec['config_sha256']}`"] + \
          [f"- {k}: `{v[:16]}…`" for k, v in rec["code_sha256"].items()]
    (out / "analysis_plan_v2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    LOG.info("Gate A record written to %s", out / "analysis_plan_v2.md")
    for d in deviations:
        LOG.warning("Deviation recorded: %s", d)
    return rec
