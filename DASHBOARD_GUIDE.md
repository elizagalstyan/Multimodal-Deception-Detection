# Phase 1 dashboard: setup and use

The dashboard is a local web app on top of the Phase 1 pipeline. It runs on your own computer at `http://127.0.0.1:8765`, and opens in your browser. It listens on this computer only, so the MU3D videos are never exposed to a network or uploaded anywhere. Every action in it runs the same `python run.py ...` command that you could type in a terminal; the dashboard adds no analysis of its own.

It works on macOS and Windows. The only difference between the two is how OpenFace runs:

| | macOS | Windows |
|---|---|---|
| OpenFace | Docker Desktop + the `algebr/openface` image (`openface.mode: docker`) | The official OpenFace 2.2.0 Windows build (`openface.mode: local`), no Docker |
| Everything else | identical | identical |

---

## 1. One-time setup

### 1.1 Get the folder
Copy `phase1_pipeline` (or unzip `phase1_pipeline.zip`) to your computer, e.g. `~/thesis/phase1_pipeline` or `C:\thesis\phase1_pipeline`.

### 1.2 Python environment (both systems)
Install Miniconda or Anaconda, then in a terminal (macOS: Terminal; Windows: **Anaconda Prompt**):

```bash
cd phase1_pipeline
conda env create -f environment.yml      # Python 3.11, ffmpeg, the pipeline and the dashboard packages
conda activate phase1
python -m pytest -q tests                # 11 tests should pass
```

If you already created the `phase1` environment for the pipeline earlier, add the dashboard packages instead:
`conda activate phase1` then `pip install -r requirements-dashboard.txt`.

### 1.3 OpenFace

**macOS (Docker).**
1. Install Docker Desktop (docker.com) and start it. In Docker Desktop > Settings > Resources, give it at least 4 CPUs and 8 GB memory.
2. Pull the image once (about 11 GB): `docker pull algebr/openface:latest`
3. Nothing else to configure: `configs/mu3d.yaml` already says `mode: docker`, and `docker_platform: linux/amd64`.
   - **Apple Silicon (M1–M4):** the image is built for Intel chips, so Docker runs it through emulation. It works, but S4 is several times slower than on an Intel machine. In the test here (Intel, Linux) OpenFace took about 35 s for a 37 s MU3D clip, so on Apple Silicon expect S4 for all 320 clips to take many hours; run it overnight, or run S4 on the Windows machine (see 1.4) and copy the `outputs/MU3D/S4_openface` folder over. Finished clips are skipped, so an interrupted S4 simply continues.

**Windows (no Docker).**
1. Download `OpenFace_2.2.0_win_x64.zip` from the OpenFace GitHub releases page and unzip it, e.g. to `C:\OpenFace_2.2.0_win_x64`.
2. In that folder, run `download_models.ps1` (right-click > Run with PowerShell). It downloads the landmark models OpenFace needs.
3. In the dashboard, go to **Data > Settings**, choose OpenFace mode **local**, and set the path to `FeatureExtraction.exe`. (This edits `openface.mode` and `openface.binary` in the config; a backup is kept.)
4. Write the version (2.2.0) in the "OpenFace version" field.

### 1.4 Using both computers
The `outputs/` folder is portable. You can, for example, run S1–S4 on Windows and the rest on the Mac: copy the whole `outputs/MU3D` folder across and keep the same config. The paths inside the outputs are relative, except the corpus folder, which you set in **Data** on each computer.

---

## 2. Start the dashboard

- **macOS:** double-click `Start Dashboard (Mac).command` (the first time: right-click > Open). Or in Terminal: `conda activate phase1` then `python start_dashboard.py`.
- **Windows:** double-click `Start Dashboard (Windows).bat`. If it says conda is not found, open **Anaconda Prompt**, `cd` to the folder, `conda activate phase1`, `python start_dashboard.py`.

The browser opens at `http://127.0.0.1:8765`. Stop the dashboard with Ctrl+C in its window. A run that is in progress stops with it; just start it again later, finished clips are skipped.

The selector at the top left chooses the corpus configuration (`configs/*.yaml`): **MU3D** for the thesis, **synthetic** for the smoke test, **Real-life Trial** for the S1–S6 pilot. A red label marks the synthetic corpus, whose numbers mean nothing.

---

## 3. A first run with MU3D, section by section

1. **Data.** Paste the folder that contains the MU3D videos (e.g. `/Users/eliza/thesis/MU3D/Videos`) and press *Save folder*. With 320 files, unzipping them into a folder and pointing the dashboard at it is faster than dragging them in. The page checks every file name against the MU3D pattern (`BF001_1PT` = race, sex, speaker, video, valence, veracity) and compares the counts with the published 320 clips / 80 speakers / 160 lies / 160 truths. Fill in the download date and the tool versions.
2. **Run pipeline.** The two cards choose the **AU pipeline** (OpenFace, S4) and the **acoustic pipeline** (WAV + eGeMAPS, S3 + S5). Choose the preset *Extraction* and press *Run*. The live log shows each step; the top bar shows progress on every page.
3. **Screening (S6).** Run *Screening* (describe). The heat map shows, for every candidate c and g, how many clips the 10 % rule would exclude; the histograms show the per-clip confidence and success distributions. This page never uses the labels. Click a cell (or type c and g), press *Save c and g to config*, and write one sentence in your analysis plan explaining the choice. Then run *Apply + assemble*. The lower half of the page lists the excluded clips, the exclusions per class, and the 20-clip visual-check form: open each clip in the frame viewer, answer yes/no, press *Save answers*.
4. **Run pipeline > Models.** Runs S7 (splits), S8 (tuning: the longest step) and S9 (training and testing). The four model conditions are on the right. Phase 1 uses all four; a subset is for quick checks, and the report says when a subset was run.
5. **Results.** Mean ± SD of MCC, balanced accuracy, F1 and AUC over the ten speaker-grouped test halves, MCC per run, pooled confusion matrices, and the table **actual vs predicted** for every clip and condition (filter by condition, by actual label, by right/wrong, by speaker group). Each clip appears in the test half of 5 of the 10 runs; the table shows its mean P(lie) and the majority prediction. These are the numbers you report.
6. **Subgroups.** The same predictions split by speaker race, sex and race × sex, with SDs over runs, and the screening exclusions per group. Descriptive only.
7. **Speakers.** One card per speaker with the four clips, their tracking quality, screening outcome and predictions.
8. **AU frame viewer.** Plays a clip with OpenFace's 68 landmarks and every active action unit glowing over its facial region (stronger glow = higher intensity), with labels. The panel on the right lists all 17 AU intensities in the current frame; below are the AU traces (red bands = frames where tracking failed) and an acoustic trace (pitch, loudness, jitter, shimmer, HNR, …) on the same time axis. Click a trace to jump there. *Key frames* picks the six moments with the most facial activity, or the peaks of one AU. *PNG* saves the current frame with its overlay, e.g. for a figure. Arrow keys step one frame; space plays.
9. **Transcripts.** Tick clips and press *Transcribe selected* (or *All without a transcript*). Whisper runs locally (faster-whisper); the model is downloaded once from huggingface.co on first use, so the computer needs internet that one time. The model "small" is a good balance on a laptop CPU; "large-v3" is the most accurate and slowest. Click a line to play it; words light up as the video plays. Each transcript is saved as `.txt`, `.srt` and `.json` (with word timestamps) in `outputs/MU3D/transcripts/`, plus one `transcripts.csv`.
10. **Predict a video.** First press *Train demo model* (after S8). Then drop one or more videos. Each one is extracted and screened exactly like the corpus, and gets P(deceptive) from each condition. If the file is named like an MU3D clip, the actual label is shown with a ✓ or ✗.
    - **This is a demo, not a thesis result.** The demo model is trained on every retained MU3D clip. An MU3D clip you upload was therefore in its training data, and the page says so and also shows that clip's real out-of-sample prediction from S9. A new video of someone outside MU3D is a fair test of the demo model, but still not part of the protocol.
11. **Gate A.** A checklist of what must be decided before Phase 2 (download date, counts, tool versions, c, g, R3, visual check, S9). When everything is met, *Freeze plan* runs S10. Afterwards the page checks that the config and the code still match the frozen hashes, and warns if they do not.
12. **Export.** Builds `outputs/MU3D/thesis_export/<timestamp>/` and a `.zip`: figures as PNG (300 dpi) and SVG; tables as CSV, LaTeX (booktabs), Markdown and one Word file; the Phase 1 report; the Gate A record.
13. **Pipeline code.** View and edit `run.py`, `phase1/*.py`, the configs and the guides. *Review & save* shows the diff, checks Python/YAML syntax, keeps a backup in `outputs/_dashboard/backups/`, and logs the change; *History* restores any earlier version. Changes take effect on the next run. Change protocol choices before S8, note every change for your Methods section, and do not change code after Gate A without a dated amendment.
14. **Run history.** Every run with its log, exact commands, the SHA-256 of the config and a fingerprint of the pipeline code. Tick two runs and press *Compare* to see whether they used the same settings and code.

---

## 3b. A quick run on a few speakers (pilot)

S7–S9 train on one half of the speakers and test on the other, so they need several speakers; one or two clips are not enough. To try the whole pipeline in minutes instead of hours:

```
python tools/make_pilot.py                 # 4 speakers = 16 clips (minimum); --speakers 8 for 32 clips
```

It copies every clip of 4 speakers (one per race × sex group) from your MU3D folder into `data/MU3D_pilot`, and writes `configs/mu3d_pilot.yaml`: a copy of your MU3D config (same OpenFace settings, c and g) with `tuning.inner_folds: 2` and its own outputs folder `outputs/MU3D_pilot`. Restart the dashboard, choose **MU3D_pilot** at the top left, and run Extraction, Screening, Models as in section 3. The real MU3D outputs are not touched.

Pilot numbers are **not** results: with 4 speakers each test half has 8 clips, so MCC jumps between values such as 0, 0.58 and 1. Use the pilot to check that every step runs on your computer and to time it. S7 stops with a clear message if there are fewer than 2 × `inner_folds` speakers.

---

## 4. Changes made to the pipeline for the dashboard

All protocol logic is unchanged. These additions were needed:

| Change | Where | Why |
|---|---|---|
| Docker command passes the binary with `--entrypoint` | `phase1/s4_openface.py` | **Bug fix.** The `algebr/openface` image's entrypoint is `/bin/bash`, so the old command made bash try to read `FeatureExtraction` as a script ("cannot execute binary file"). Found when running OpenFace on two MU3D clips. |
| `openface.docker_platform: linux/amd64` | configs, `s4_openface.py` | Lets Docker on Apple Silicon run the Intel-only image. |
| OpenFace flags `[-aus, -2Dfp, -pose]` (was `[-aus]`) | configs | Adds the 68 landmarks and head pose for the frame viewer. The AU values and the S6/S6b inputs are unchanged. |
| `evaluation.conditions` / `--conditions` | `models.py`, `s8_tuning.py`, `s9_train_eval.py`, `run.py` | Run a subset of the four conditions (e.g. AU-only). Default: all four. The report states when a subset was run, and the sensitivity statement is only written when both fusion conditions are present. |
| `video.fps_tolerance: 0.001` (S2 used a fixed 0.05) | `s2_metadata.py`, `demo_model.py`, configs | 29.97 fps clips (e.g. BF001_1PT) are now resampled to exactly 30 fps before OpenFace, so the AU and acoustic streams do not drift apart. |
| `train_model` / `predict_probs` split out of `fit_predict` | `models.py` | Reused by the demo model. Training is bit-for-bit identical (checked: same Phase 1 numbers on the synthetic corpus before and after). |
| `demo_train`, `predict`, `transcribe` commands | `run.py`, `phase1/demo_model.py`, `phase1/transcribe.py` | Dashboard helpers; not protocol steps. |
| `tools/make_pilot.py`; S7 minimum-speaker check | `tools/`, `phase1/s7_splits.py` | Quick pilot runs on a few speakers; a clear message instead of a crash in S8 when too few speakers are left. |
| MU3D-style names and schematic landmarks in the synthetic corpus | `tools/make_synthetic_corpus.py` | So the smoke test exercises the real MU3D file-name pattern, the subgroup page and the frame viewer. |

---

## 5. Troubleshooting

- **"Docker installed but not running"** (Overview): start Docker Desktop and wait until it says it is running.
- **S4 fails with "could not be started"**: on Windows check the `FeatureExtraction.exe` path in Data; on macOS check `docker info` works in a terminal.
- **A video does not play in the viewer**: the first time a clip is opened the dashboard makes a small browser-playable `.mp4` copy (`outputs/MU3D/dashboard_cache/`), which takes a few seconds. If it still fails, check that the corpus folder in Data is right.
- **No landmarks in the viewer**: the clip's OpenFace output was made with `-aus` only. Re-run S4 with "Redo clips" ticked.
- **Transcription fails with a download error**: the computer needs internet the first time each Whisper model size is used.
- **Port in use**: `python start_dashboard.py --port 9000`.
- **Everything from a terminal**: every dashboard action is a `run.py` command; the exact command of each run is shown in Run history.
