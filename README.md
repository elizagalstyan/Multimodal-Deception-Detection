# Phase 1 pipeline (Assignment 8, steps S1–S10)

Runnable code for Phase 1 of the thesis *Multimodal Deception Detection in Low-Stakes Environments via Synchronized Acoustic and Facial Action Unit Fusion*: OpenFace AU and openSMILE eGeMAPS extraction, label-blind quality screening, feature assembly, speaker-grouped 5×2 splits, tuning, the four unsynchronised reference conditions, Phase 1 descriptives with the sensitivity statement, and the Gate A record.

**Start with [RUN_GUIDE.md](RUN_GUIDE.md).** It covers setup, where to run each part, every command, and what each output shows.

**Dashboard:** `python start_dashboard.py` (or double-click `Start Dashboard (Mac).command` / `Start Dashboard (Windows).bat`) opens a local web app for data upload, pipeline runs, results, subgroup breakdowns, the AU frame viewer, transcripts, single-video demo predictions, Gate A, thesis export and code editing. See [DASHBOARD_GUIDE.md](DASHBOARD_GUIDE.md); on Windows, follow [WINDOWS_STEP_BY_STEP.md](WINDOWS_STEP_BY_STEP.md).

```
run.py                     command-line entry point:  python run.py --config <yaml> <step>
start_dashboard.py         local dashboard (http://127.0.0.1:8765); code in dashboard/
configs/mu3d.yaml          confirmatory corpus
configs/real_life_trial.yaml   pipeline check only (S1–S6; classification disabled)
configs/template_any_corpus.yaml   Bag-of-Lies, DOLOS, SRQ2 set, audio-only pilots
phase1/                    one module per protocol step + models.py + stats.py
tools/make_synthetic_corpus.py   synthetic smoke-test corpus (numbers are meaningless)
tools/run_syncnet.py       recording-level audio-lip offset check (rule R3)
tests/                     unit tests:  python -m pytest -q tests
```

Data are not included. Keep the corpus videos on your own machine, as the licence requires.
