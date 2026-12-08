"""Thesis export: figures (PNG 300 dpi + SVG) and tables (CSV, LaTeX, Markdown, Word) built from
the pipeline outputs. Nothing is computed beyond what the dashboard views already show.

Output: outputs/<dataset>/thesis_export/<timestamp>/ plus a .zip of that folder.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from phase1.common import Config

from . import analysis
from .core import CONDITION_LABELS, now, read_csv, stamp, step_path

COLORS = {"au_only": "#2a78d6", "audio_only": "#eb6834", "late_fusion": "#1baf7a", "early_zero": "#eda100"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
    return plt


def _save(fig, d: Path, name: str, files: list) -> None:
    for ext in ("png", "svg"):
        p = d / f"{name}.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None, bbox_inches="tight")
        files.append(str(p))


def _tex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("±", r"$\pm$")
    lines = [r"\begin{table}[ht]", r"\centering", f"\\caption{{{esc(caption)}}}", f"\\label{{{label}}}",
             r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(esc(v) for v in r.tolist()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(map(str, r.tolist())) + " |" for _, r in df.iterrows()]
    return "\n".join(out) + "\n"


def _docx(tables: list[tuple[str, pd.DataFrame]], path: Path) -> bool:
    try:
        import docx
        from docx.shared import Pt
    except ImportError:
        return False
    doc = docx.Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(11)
    for title, df in tables:
        doc.add_paragraph().add_run(title).italic = True
        t = doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Table Grid"
        for j, c in enumerate(df.columns):
            t.rows[0].cells[j].text = str(c)
        for _, r in df.iterrows():
            cells = t.add_row().cells
            for j, v in enumerate(r.tolist()):
                cells[j].text = str(v)
        doc.add_paragraph()
    doc.save(path)
    return True


def _write_table(df: pd.DataFrame, d: Path, name: str, caption: str, files: list, word: list) -> None:
    df.to_csv(d / f"{name}.csv", index=False)
    (d / f"{name}.tex").write_text(_tex(df, caption, f"tab:{name}"), encoding="utf-8")
    (d / f"{name}.md").write_text(f"*{caption}*\n\n" + _md(df), encoding="utf-8")
    files += [str(d / f"{name}.{e}") for e in ("csv", "tex", "md")]
    word.append((caption, df))


def _pm(m, s, nd=3):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "–"
    return f"{m:.{nd}f} ± {s:.{nd}f}" if s is not None and not (isinstance(s, float) and np.isnan(s)) else f"{m:.{nd}f}"


def build(cfg: Config) -> dict:
    plt = _plt()
    root = cfg.out_root / "thesis_export" / stamp()
    fig_d, tab_d = root / "figures", root / "tables"
    fig_d.mkdir(parents=True, exist_ok=True)
    tab_d.mkdir(parents=True, exist_ok=True)
    files, word, notes = [], [], []
    synthetic = cfg.get("dataset.role") != "confirmatory"
    if synthetic:
        notes.append(f"Dataset role is '{cfg.get('dataset.role')}': these outputs are NOT thesis results.")

    # ---- Phase 1 descriptives
    s9 = step_path(cfg, "s9")
    desc = read_csv(s9 / "phase1_descriptives.csv")
    mt = read_csv(s9 / "metrics_by_run.csv")
    if desc is not None and mt is not None:
        desc = desc.rename(columns={desc.columns[0]: "condition"})
        conds = list(desc["condition"])
        t = pd.DataFrame({
            "Condition": [CONDITION_LABELS[c] for c in conds],
            "MCC": [_pm(r.mcc_mean, r.mcc_sd) for r in desc.itertuples()],
            "Balanced accuracy": [_pm(r.balanced_accuracy_mean, r.balanced_accuracy_sd) for r in desc.itertuples()],
            "F1 (lie)": [_pm(r.f1_mean, r.f1_sd) for r in desc.itertuples()],
            "AUC": [_pm(r.auc_mean, r.auc_sd) for r in desc.itertuples()],
            "Degenerate runs": [int(r.n_degenerate_runs) for r in desc.itertuples()]})
        _write_table(t, tab_d, "phase1_descriptives",
                     f"Phase 1 reference conditions on {cfg.name}: mean ± SD over the ten speaker-grouped test halves (5×2cv).",
                     files, word)
        # MCC by run
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        for i, c in enumerate(conds):
            v = mt.loc[mt["condition"] == c, "mcc"].to_numpy()
            ax.scatter(np.full(len(v), i) + np.linspace(-0.14, 0.14, len(v)), v, s=22, color=COLORS[c],
                       edgecolor="white", linewidth=0.8, zorder=3)
            ax.errorbar(i + 0.3, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", color=INK,
                        ms=4, capsize=3, lw=1.2, zorder=4)
        ax.axhline(0, color=MUTED, lw=0.8, ls="--")
        ax.set_xticks(range(len(conds)), [CONDITION_LABELS[c] for c in conds])
        ax.set_ylabel("MCC on the test half")
        ax.set_ylim(-1.05, 1.05)
        ax.grid(axis="x", visible=False)
        _save(fig, fig_d, "fig_mcc_by_run", files)
        plt.close(fig)
        # pooled confusion matrices
        pooled = read_csv(s9 / "pooled_confusion.csv")
        if pooled is not None:
            pooled = pooled.rename(columns={pooled.columns[0]: "condition"}).set_index("condition")
            fig, axes = plt.subplots(1, len(conds), figsize=(2.3 * len(conds), 2.4))
            axes = np.atleast_1d(axes)
            for ax, c in zip(axes, conds):
                r = pooled.loc[c]
                m = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=float)
                ax.imshow(m / m.sum(), cmap="Blues", vmin=0, vmax=0.6)
                for (i, j), v in np.ndenumerate(m):
                    ax.text(j, i, f"{int(v)}", ha="center", va="center",
                            color="white" if v / m.sum() > 0.35 else INK, fontsize=10)
                ax.set_xticks([0, 1], ["truth", "lie"])
                ax.set_yticks([0, 1], ["truth", "lie"])
                ax.set_xlabel("predicted")
                ax.set_title(CONDITION_LABELS[c], fontsize=9)
                ax.grid(False)
            axes[0].set_ylabel("actual")
            fig.tight_layout()
            _save(fig, fig_d, "fig_confusion_pooled", files)
            plt.close(fig)
        cp = analysis.clip_predictions(cfg)
        if cp is not None:
            cp.to_csv(tab_d / "clip_predictions_out_of_sample.csv", index=False)
            files.append(str(tab_d / "clip_predictions_out_of_sample.csv"))
        sens = s9 / "sensitivity_statement.json"
        if sens.exists():
            shutil.copy(sens, tab_d / "sensitivity_statement.json")
            files.append(str(tab_d / "sensitivity_statement.json"))
        if (s9 / "phase1_report.md").exists():
            shutil.copy(s9 / "phase1_report.md", root / "phase1_report.md")
            files.append(str(root / "phase1_report.md"))
    else:
        notes.append("S9 results not found: no result tables or figures were made.")

    # ---- fairness
    fa = analysis.fairness(cfg)
    if fa.get("available"):
        f = pd.DataFrame(fa["summary"])
        f = f[f["grouping"] == "race_sex"]
        if not f.empty:
            t = pd.DataFrame({"Group": f["group"], "Condition": f["condition"].map(CONDITION_LABELS),
                              "Speakers": f["n_speakers"], "Clips per run": f["clips_per_run"].round(1),
                              "MCC": [_pm(a, b) for a, b in zip(f["mcc_mean"], f["mcc_sd"])],
                              "Accuracy": [_pm(a, b) for a, b in zip(f["accuracy_mean"], f["accuracy_sd"])],
                              "Lies detected (TPR)": [_pm(a, b) for a, b in zip(f["tpr_lie_mean"], f["tpr_lie_sd"])],
                              "Truths kept (TNR)": [_pm(a, b) for a, b in zip(f["tnr_truth_mean"], f["tnr_truth_sd"])]})
            _write_table(t, tab_d, "subgroup_race_sex",
                         "Descriptive subgroup breakdown (speaker race × sex) of the out-of-sample predictions: mean ± SD over runs.",
                         files, word)
            groups = sorted(f["group"].unique())
            conds = [c for c in CONDITION_LABELS if c in set(f["condition"])]
            fig, ax = plt.subplots(figsize=(6.6, 3.4))
            w = 0.8 / len(conds)
            for k, c in enumerate(conds):
                sub = f[f["condition"] == c].set_index("group").reindex(groups)
                x = np.arange(len(groups)) + (k - (len(conds) - 1) / 2) * w
                ax.bar(x, sub["mcc_mean"].fillna(0), w * 0.9, color=COLORS[c], label=CONDITION_LABELS[c])
                ax.errorbar(x, sub["mcc_mean"].fillna(0), yerr=sub["mcc_sd"].fillna(0), fmt="none",
                            ecolor=MUTED, lw=0.8, capsize=2)
            ax.axhline(0, color=MUTED, lw=0.8)
            ax.set_xticks(range(len(groups)), groups)
            ax.set_ylabel("MCC (mean ± SD over runs)")
            ax.legend(frameon=False, fontsize=8, ncol=2)
            ax.grid(axis="x", visible=False)
            _save(fig, fig_d, "fig_subgroup_mcc", files)
            plt.close(fig)

    # ---- screening
    s6 = step_path(cfg, "s6")
    thr = read_csv(s6 / "describe" / "threshold_table.csv")
    if thr is not None:
        piv = thr.pivot(index="c", columns="g", values="clips_excluded_pct")
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        im = ax.imshow(piv.to_numpy(), cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(piv.columns)), [str(g) for g in piv.columns])
        ax.set_yticks(range(len(piv.index)), [f"{c:g}" for c in piv.index])
        ax.set_xlabel("interpolation gap g (frames)")
        ax.set_ylabel("confidence threshold c")
        for (i, j), v in np.ndenumerate(piv.to_numpy()):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > np.nanmax(piv.to_numpy()) * 0.6 else INK)
        fig.colorbar(im, ax=ax, label="% clips excluded (10% rule)")
        ax.grid(False)
        _save(fig, fig_d, "fig_screening_threshold_grid", files)
        plt.close(fig)
    q = read_csv(s6 / "describe" / "tracking_quality_by_clip.csv")
    if q is not None:
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
        ax[0].hist(q["conf_mean"], bins=30, color=COLORS["au_only"], edgecolor="white", linewidth=0.6)
        ax[0].set(xlabel="per-clip mean OpenFace confidence", ylabel="clips")
        ax[1].hist(q["success_rate"], bins=30, color=COLORS["au_only"], edgecolor="white", linewidth=0.6)
        ax[1].set(xlabel="per-clip tracking success rate")
        fig.tight_layout()
        _save(fig, fig_d, "fig_tracking_quality", files)
        plt.close(fig)
    bc = read_csv(s6 / "apply" / "exclusions_by_class.csv")
    if bc is not None:
        bc = bc.rename(columns={bc.columns[0]: "Class"})
        _write_table(bc, tab_d, "exclusions_by_class", "Clips excluded in S6 screening, by class and rule.", files, word)
    sb = read_csv(step_path(cfg, "s7", "split_balance.csv"))
    if sb is not None:
        _write_table(sb, tab_d, "split_balance", "Speaker-grouped 5×2 splits: size and class balance of each half.",
                     files, word)
    s2 = read_csv(step_path(cfg, "s2", "metadata.csv"))
    if s2 is not None:
        t = pd.DataFrame([{"Clips": len(s2), "Total duration (h)": round(s2["duration_s"].sum() / 3600, 2),
                           "Median duration (s)": round(s2["duration_s"].median(), 1),
                           "Frame rates": ", ".join(f"{v:g}" for v in sorted(s2["fps"].dropna().unique())),
                           "Resolutions": ", ".join(sorted({f"{int(w)}×{int(h)}" for w, h in zip(s2["width"], s2["height"]) if pd.notna(w)})),
                           "Audio sample rates": ", ".join(str(int(v)) for v in sorted(s2["audio_sample_rate"].dropna().unique()))}])
        _write_table(t, tab_d, "corpus_technical", f"Technical properties of {cfg.name} (S2).", files, word)
    ga = step_path(cfg, "s10", "analysis_plan_v2.md")
    if ga.exists():
        shutil.copy(ga, root / "analysis_plan_v2.md")
        files.append(str(root / "analysis_plan_v2.md"))
    if word and _docx(word, tab_d / "all_tables.docx"):
        files.append(str(tab_d / "all_tables.docx"))
    (root / "README.txt").write_text(
        f"Thesis export of {cfg.name}, made {now()} by the Phase 1 dashboard from {cfg.path.name}.\n"
        + "\n".join(notes) + "\nFigures: PNG at 300 dpi and SVG. Tables: CSV, LaTeX (booktabs), Markdown, Word.\n",
        encoding="utf-8")
    zip_path = shutil.make_archive(str(root), "zip", root_dir=root)
    return {"folder": str(root), "zip": zip_path, "files": files, "notes": notes}
