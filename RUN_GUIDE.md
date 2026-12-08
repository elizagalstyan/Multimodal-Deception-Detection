# Phase 1 pipeline: run guide

> **Dashboard:** every step below can also be run from the local dashboard (`python start_dashboard.py`). See [DASHBOARD_GUIDE.md](DASHBOARD_GUIDE.md).

Eliza Galstyan, CIS 2. Thesis: *Multimodal Deception Detection in Low-Stakes Environments via Synchronized Acoustic and Facial Action Unit Fusion*.

This guide explains how to run Phase 1 of the experiment as it is defined in Assignment 8 (protocol steps S1–S10), on which machine each part runs, and what every output shows. Phase 1 covers feature extraction, quality screening, the speaker-grouped splits and the four unsynchronised reference conditions (AU-only, audio-only, late fusion, zero-lag early fusion). It produces descriptive results only and tests no hypothesis. The lag-aware and random-lag conditions, τ̂ estimation and the confirmatory test belong to Phase 2 (S11–S13) and are not run here.

---

## 1. Overview: one script per protocol step

| Command | A8 step | What it does | Main output | What the output shows |
|---|---|---|---|---|
| `s1` | S1 | Lists every clip, assigns speaker and label, computes SHA-256 checksums | `S1_manifest/manifest.csv`, `checksums.sha256`, `s1_summary.json` | Whether you have the corpus the paper describes (MU3D: 320 clips, 80 speakers, 160 lies, 160 truths). A mismatch is reported, not corrected. |
| `s2` | S2 | Reads frame rate, resolution, duration and audio sample rate with ffprobe | `S2_metadata/metadata.csv`, `s2_summary.json` | Technical facts for your Data section; flags files that are not 30 fps (resampled in S4) or that have no audio. |
| `s3` | S3 | Extracts mono 16-bit WAV with ffmpeg at one fixed sample rate | `S3_audio/wav/`, `commands.log` | The exact command per clip (reproducibility). |
| `s4` | S4 | OpenFace 2.x FeatureExtraction: 17 AU intensities, confidence and success per frame | `S4_openface/au/<clip>.csv`, `s4_status.csv` | Frame-level AU series and how well each clip was tracked. |
| `s5` | S5 | openSMILE eGeMAPSv02: 25 LLDs every 10 ms, averaged onto the 30 fps grid; F0 masked in unvoiced frames | `S5_egemaps/lld_video/<clip>.csv`, `s5_status.csv` | Frame-level acoustic series on the same grid as the AUs, and the voiced proportion per clip. |
| `s6 --mode describe` | S6 | Label-blind tracking-quality distributions | `S6_screening/describe/threshold_table.csv`, plots | The evidence you use to fix the confidence threshold c and the interpolation gap g. |
| `s6 --mode apply` | S6 | Applies the exclusion rules of A8 Table 2 | `S6_screening/apply/exclusion_log.csv`, `exclusions_by_class.csv`, `exclusions_by_speaker.csv`, `retained_clips.csv` | Which clips leave the study and why, counted per class and per speaker. |
| `s6 --mode visual` | S6 (quality check) | Draws the seeded sample of 20 clips for visual inspection | `S6_screening/visual/visual_check_sample.csv` | The form you fill in to confirm that tracking follows the target speaker. |
| `s6b` | (assembly) | Puts AU and acoustic series side by side, frame by frame, with no shift; trims 15 frames per end | `S6b_features/feature_index.csv`, `clips/*.npz`, `corpus_feature_summary.csv` | The analysis-ready data set and its size after screening. |
| `s7` | S7 | Five speaker-grouped halvings (seeds 1–5), ten runs | `S7_splits/splits.json`, `runs.csv`, `split_balance.csv` | That no speaker is in both halves of a run, and the class balance of each half. |
| `s8` | S8 | Random search: 20 shared candidate configurations, inner speaker-grouped 3-fold validation inside each training half | `S8_tuning/tuning_log.csv`, `selected_params.json` | Which hyperparameters each condition chose in each run, and the inner-validation MCC. |
| `s9` | S9 | Trains and tests the four reference conditions on the ten runs | `S9_results/phase1_report.md`, `phase1_descriptives.csv`, `predictions.csv`, `metrics_by_run.csv`, `sensitivity_statement.json`, `timing.json`, `mcc_by_run.png` | The Phase 1 result: reference levels of MCC, balanced accuracy, F1 and AUC; the sensitivity statement; pilot timing. |
| `s10` | S10 (Gate A) | Writes the frozen analysis plan v2 with hashes of the config and the code | `S10_gateA/analysis_plan_v2.md` / `.json` | The timestamped record that fixes all Phase 2 settings before any lag condition is run. |

Shortcuts: `extract` runs S1–S5 in order, and `model` runs S7–S9 in order.

---

## 2. Where to run each part

| Part | Where | Why |
|---|---|---|
| Setup and synthetic smoke test | Your own computer | It checks that Python, ffmpeg and openSMILE work before any real data arrive. |
| S1–S6 (extraction and screening) | Your own computer, with the videos on its disk | The MU3D licence (CC BY-NC-ND 3.0 US) and its usage agreement probably restrict where the videos may be copied. Keep them local and do not upload them to cloud storage, Colab or this project folder unless the agreement allows it. OpenFace runs through Docker or the Windows build. |
| S7–S9 (models) | Your own computer (a CPU is sufficient), or a GPU machine | The models are small 1D CNNs on 42 or fewer channels. Phase 1 needs 3 conditions × 10 runs × (20 candidates × 3 inner folds + 1 final fit) = 1,830 fits. `S9_results/timing.json` reports the measured time per fit and projects Phase 2. If you move only the extracted features (the `S6b_features` folder) to Colab, check first that the agreement allows sharing derived features; A8 lists this as unresolved. |
| S10 | Same computer as S9 | It hashes the exact code and configuration that produced the results. |

You can run all commands from a terminal (Windows: Anaconda Prompt or PowerShell; macOS/Linux: Terminal) inside the `phase1_pipeline` folder.

---

## 3. Step 0: setup (once)

**3.1 Get the folder.** Copy `phase1_pipeline` from the project files to your computer, for example to `C:\thesis\phase1_pipeline` or `~/thesis/phase1_pipeline`.

**3.2 Python environment and ffmpeg.** With Anaconda or Miniconda (recommended, because it also installs ffmpeg):

```bash
cd phase1_pipeline
conda env create -f environment.yml
conda activate phase1
```

Without conda: install Python 3.10–3.12 and ffmpeg (Windows: `winget install ffmpeg`; macOS: `brew install ffmpeg`), then run `pip install -r requirements.txt`. openSMILE needs no separate installation, because the `opensmile` Python package includes the eGeMAPSv02 configuration.

**3.3 OpenFace 2.x.** Choose one option and set it under `openface:` in the config.

- *Windows:* download the OpenFace 2.2.0 Windows release from the OpenFace GitHub releases page, unzip it, and run its model download script (`download_models.ps1`). Set `mode: local` and `binary:` to the path of `FeatureExtraction.exe`.
- *Any OS with Docker Desktop:* `docker pull algebr/openface:latest` (a community image of OpenFace 2.x). Set `mode: docker`. Check where the binary is inside the image with `docker run --rm --entrypoint ls algebr/openface:latest /home/openface-build/build/bin`, and correct `docker_binary` if the path differs.
- *OpenFace already run elsewhere:* set `mode: precomputed` and point `precomputed_dir` at the folder of `<clip_id>.csv` files.

Write the OpenFace version you installed under `tool_versions:` in the config. A8 Table 9 fixes the tool versions in Month 3.

**3.4 Check the installation.**

```bash
python -m pytest -q tests                      # 8 tests of the statistics, splits, shifting and F0 masking
python tools/make_synthetic_corpus.py          # builds a SYNTHETIC test corpus + configs/synthetic.yaml
python run.py --config configs/synthetic.yaml extract
python run.py --config configs/synthetic.yaml s6 --mode describe
python run.py --config configs/synthetic.yaml s6 --mode apply
python run.py --config configs/synthetic.yaml s6b
python run.py --config configs/synthetic.yaml model
python run.py --config configs/synthetic.yaml s10
```

The synthetic corpus consists of test-pattern videos, tones and random AU series with an artificial label signal. Its numbers mean nothing and must never be reported. The test only shows that every step runs on your machine. In the synthetic run, OpenFace is replaced by precomputed CSVs. Test OpenFace itself on the pilot data in Section 4.

---

## 4. Pilot: Real-life Trial (S1–S6 only, while the MU3D password is pending)

A8 uses Real-life Trial only to debug and time S1–S6. The config sets `allow_classification: false`, so S7–S9 refuse to run for it.

1. Download the Real-life Deception dataset from Rada Mihalcea's downloads page and unzip it to `data/Real-life_Deception_Detection_2016/`. The config expects `Clips/Deceptive/` and `Clips/Truthful/` below that folder. If the folder names in the archive differ, edit `root` and `label_map` in `configs/real_life_trial.yaml`.
2. Run:

```bash
python run.py --config configs/real_life_trial.yaml extract
python run.py --config configs/real_life_trial.yaml s6 --mode describe
```

3. What to look at: `S4_openface/s4_status.csv` (does OpenFace run, and how long does a clip take; see `logs/`), `S2_metadata/s2_summary.json` (frame rates; courtroom videos are often not 30 fps, which tests the resampling), and the S6 plots. Courtroom footage includes other people and camera changes, so poor tracking is expected. These values are for debugging only. Do **not** choose c and g from them: A8 fixes c and g from the MU3D distributions.

The release has no speaker IDs, so each clip counts as its own speaker. That is harmless for S1–S6 and is one reason this corpus cannot be used for grouped evaluation.

---

## 5. Confirmatory run: MU3D

### 5.1 Before S1: put the data in place

Unzip the MU3D package (after you receive the password) so that the videos sit under `data/MU3D/Videos/`, or set `dataset.root` in `configs/mu3d.yaml` to wherever they are. Fill in `download_date`.

**Verify the speaker and label parsing.** The config assumes file names such as `BF001_1PT` (race, sex, target number, video number, valence P/N, veracity T/L). I could not check this against the actual files, so confirm it against the codebook's video-level tab. S1 compares the counts with the published 320 / 80 / 160 / 160 and warns about any mismatch. If the names follow another scheme, edit `pattern`, or switch to `adapter: metadata_csv` and build the CSV from the codebook (`configs/metadata_template.csv` shows the columns).

### 5.2 Extraction (S1–S5)

```bash
python run.py --config configs/mu3d.yaml extract
```

Check after it finishes:
- `S1_manifest/s1_summary.json`: all four count checks show `"match": true`.
- `S2_metadata/s2_summary.json`: expected 30 fps and 1,280 × 720; about 3.2 h in total. Report any discrepancy (A8, Section 4).
- `S4_openface/s4_status.csv` and `S5_egemaps/s5_status.csv`: every clip `ok`. Rerun failed clips with the same command, since finished clips are skipped.

### 5.3 Screening (S6): the first decision point

```bash
python run.py --config configs/mu3d.yaml s6 --mode describe
```

Open `S6_screening/describe/threshold_table.csv` and the two PNG plots. For each candidate c (confidence threshold) and g (longest gap that is interpolated), the table shows the mean percentage of failed frames and how many clips the 10 % rule would exclude. This step never reads the labels.

Choose c and g, write them into `configs/mu3d.yaml` (`screening.confidence_threshold`, `screening.max_interp_gap`), and write one sentence in your analysis plan explaining why. A defensible rule is to take the value at which the confidence distribution separates tracked from lost frames and the shortest g that bridges isolated dropouts (blinks, brief occlusions) without bridging real losses of tracking. The pipeline does not choose for you, because A8 makes this your documented decision. Then:

```bash
# optional but in the protocol: recording-level audio-lip offset (rule R3)
python tools/run_syncnet.py --config configs/mu3d.yaml --syncnet-dir ../syncnet_python
#   then set screening.sync_check.method: syncnet
python run.py --config configs/mu3d.yaml s6 --mode apply
python run.py --config configs/mu3d.yaml s6 --mode visual          # add --render for overlay videos
python run.py --config configs/mu3d.yaml s6b
```

- **SyncNet (R3).** Install syncnet_python first (instructions at the top of `tools/run_syncnet.py`). It works at 25 fps, and S6 converts its offsets to 30 fps frames before applying the ±2-frame rule. If you skip it, S6 logs "R3 not applied" as a protocol deviation, and the Gate A record lists it. On first use, check two or three offsets by hand, because the parser relies on syncnet_python's printed output.
- **Visual check.** Watch the 20 clips listed in `visual_check_sample.csv` (or the `--render` overlays) and fill in the yes/no column. Report the result in your Data section.
- **What S6 shows.** `exclusion_log.csv` lists every excluded clip with all the rules it failed. `exclusions_by_class.csv` shows whether exclusions fall unevenly on lies or truths, which you must report because it could bias the comparison. `exclusions_by_speaker.csv` shows whether a speaker was lost entirely.

### 5.4 Models (S7–S9)

```bash
python run.py --config configs/mu3d.yaml s7
python run.py --config configs/mu3d.yaml s8        # longest step; resumable
python run.py --config configs/mu3d.yaml s9
```

S8 saves one file per run and condition, so after an interruption you simply run it again. To use several CPU cores, start `s8 --run 0` … `s8 --run 9` in separate terminals, then run `s8` once more without `--run` to collect the results.

### 5.5 Gate A (S10)

Run this only after S9, and before any Phase 2 code touches the data:

```bash
python run.py --config configs/mu3d.yaml s10
```

`S10_gateA/analysis_plan_v2.md` records c, g, the lag window (±15 frames), the tuning budget, 2,000 bootstrap resamples, the SRQ1 criterion, the sensitivity statement, the exclusion counts, software versions and the SHA-256 of the config and of every script. If you pre-register (optional in A8), this is the file to upload to OSF. After Gate A, do not change these values. If one must change, write a dated amendment and report it.

---

## 6. How to read the Phase 1 results (`S9_results/phase1_report.md`)

- **Table of the four conditions.** Each cell is the mean ± SD over the ten speaker-grouped test halves. MCC ranges from −1 to +1, and 0 means chance-level agreement. Given that human raters were near chance on MU3D (about .52 accuracy, Lloyd et al., 2019), low values are plausible and are not a pipeline fault. Balanced accuracy is around 0.5 at chance, and AUC around 0.5 at chance. F1 treats the lie class as positive and can look acceptable even when MCC is near zero, which is why MCC is the decision metric.
- **What the comparison means in Phase 1.** Whether either fusion condition beats the better unimodal condition indicates whether fusion helps at all on this corpus (A8 Table 6). Phase 1 reports this descriptively and does not test it. Zero-lag early fusion is also the reference level for Phase 2's Baseline 1.
- **Degenerate runs.** These are runs in which a model predicted one class for every test clip. Their MCC is set to 0. Several degenerate runs for one condition signal that the model is not learning and should be reported.
- **Pooled confusion matrices.** They show whether errors are symmetric or whether a model leans towards "lie" or "truth".
- **Sensitivity statement.** This is the smallest mean ΔMCC that the combined 5×2cv F test (α = .05) could detect, given the run-to-run variability observed between zero-lag early fusion and late fusion. It is computed in closed form: the observed differences are centred and shifted by δ until the F statistic reaches F₀.₉₅(10, 5). This tells readers which effect sizes a Phase 2 null result can rule out. It is a property of the design, not a finding.
- **`mcc_by_run.png`.** It shows the spread across the ten runs. Large spread means low power, and the sensitivity statement quantifies it.
- **Timing.** `timing.json` gives seconds per fit and the projected hours for Phase 2's two added conditions. Use it for the feasibility update and to confirm the tuning budget at Gate A (A8 Table 9).

---

## 7. Implementation choices that A8 does not fix

These choices were needed to make the protocol executable. Each one is set in the config or the code, and each should be stated in your Methods section or in the Gate A record. Change any of them **before** S8 if you disagree.

| Choice | Value in the pipeline | Where |
|---|---|---|
| Audio extraction | ffmpeg, mono, 16 kHz, PCM 16-bit (A8 leaves tool and rate unresolved) | `audio.sample_rate` |
| Frame-rate resampling | Any clip not at exactly 30 fps (tolerance 0.001 fps, so 29.97 fps NTSC clips are included) is resampled to 30 fps with ffmpeg before OpenFace, so AU frames and the 30 fps acoustic grid do not drift apart (about 1 frame per 33 s at 29.97 fps) | `video.fps_tolerance` |
| 10 ms → 30 fps mapping | Mean of the LLD frames whose start time falls in the video frame's interval | `s5_egemaps.py` |
| Unvoiced masking | F0 only, as in A8; other `*_sma3nz` descriptors stay as openSMILE writes them | `audio.mask_unvoiced` |
| Failed-frame share | Computed after short gaps (≤ g) are interpolated, so only long gaps count against the 10 % rule | `s6_screening.py` |
| Remaining missing values | After z-scoring with training-half statistics, missing values are set to 0 (the training mean) | `training.normalisation` |
| Halvings | Random assignment of speakers to equal halves, not stratified (A3 said "stratified"; A8 says random; MU3D is balanced within speaker, so the halves are balanced anyway) | `s7_splits.py` |
| CNN | 3 dilated Conv1d layers (kernel 5, dilations 1, 2, 4 → 29-frame ≈ 0.97 s receptive field), ReLU, dropout, masked global average pooling, linear output; class-weighted BCE; AdamW | `model:` |
| Training input | Random 10 s crops per clip and epoch; the full clip at test time | `model.train_crop_frames` |
| Search space | channels {16, 32, 64}, dropout {0–0.5}, learning rate 1e-4–3e-3 (log), weight decay 1e-5–1e-2 (log), batch {8, 16, 32}, epochs {20, 40, 60} | `tuning.space` |
| Candidate draw | 20 candidates drawn once (seed 2026) and shared by every condition and run | `tuning.seed` |
| Selection criterion | Highest mean inner MCC; ties broken by inner AUC | `s8_tuning.py` |
| Seeds | Network initialisation 1000 + run (same for all conditions); inner folds 100 + run; failed training repeated once with seed + 1 and logged | `training.init_seed` |
| Undefined MCC | Set to 0 when a model predicts one class; such runs are flagged as degenerate | `stats.py` |

---

## 8. What I could not verify here

- **OpenFace was not run in this environment.** The S4 code was tested with OpenFace-format CSVs, and the parsing follows OpenFace 2.x's documented output columns. The Docker image path and the Windows binary call need one real test, which the Real-life Trial pilot provides.
- **The MU3D file-name pattern and the Real-life Trial folder names** are assumptions. S1's count checks will expose a wrong assumption immediately.
- **SyncNet output parsing** depends on syncnet_python's printed format. Check it by hand once.
- No result in this folder comes from real data. The only results produced so far are the synthetic smoke test's.

---

## 9. Troubleshooting

| Message | Fix |
|---|---|
| `STOPPED: Missing input …  Run step sX first.` | Run the named step first; steps depend on each other in the order of Section 1. |
| `ffprobe not found` / `ffmpeg not found` | Install ffmpeg (Section 3.2) and reopen the terminal. |
| `OpenFace could not be started` | Check `openface.binary` (local) or that Docker Desktop is running (docker). |
| `screening.confidence_threshold (c) … not set` | Run `s6 --mode describe`, choose c and g, and write them into the config. |
| `allow_classification: false` | Expected for Real-life Trial: the protocol forbids classification results on that corpus. |
| S1 `MISMATCH` warnings | Fix the adapter pattern or the data folder. If the corpus really differs from the paper, report the discrepancy. |

## 10. Next: Phase 2

Phase 2 (S11–S13) needs no change to anything above. `models.build_input(..., tau=k)` already shifts the acoustic stream by k frames inside the 15-frame trimming margin, and `stats.combined_5x2cv_f` and `stats.speaker_bootstrap_delta` (both unit-tested) implement the confirmatory test and its interval. The τ̂ estimator, the mismatched-pair null and the two lag conditions will be added after Gate A.
