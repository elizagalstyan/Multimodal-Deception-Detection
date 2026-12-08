# Running the Phase 1 dashboard on Windows: step by step

This guide assumes a normal Windows 10 or 11 laptop and no programming set-up. It uses these example folders; you may choose others, but then use your own paths everywhere below:

| What | Folder used in this guide |
|---|---|
| The pipeline and dashboard | `C:\thesis\phase1_pipeline` |
| OpenFace | `C:\OpenFace_2.2.0_win_x64` |
| The MU3D videos | `C:\thesis\MU3D\Videos` |

Avoid putting these inside OneDrive (for example `Documents` or `Desktop` when OneDrive backup is on): OneDrive may upload the MU3D videos to the cloud, which the licence may not allow, and syncing large output folders slows the pipeline down.

Total time for the set-up: about 45–60 minutes, most of it waiting for downloads.

---

## Part A. Install the tools (once)

### A1. Install Miniconda (Python + package manager)
1. In your browser, search for **"Miniconda download"** and open the page on `anaconda.com` (docs.anaconda.com/miniconda).
2. Download **Miniconda3 Windows 64-bit** (the `.exe` installer).
3. Double-click the downloaded file. Click **Next**, **I Agree**, choose **Just Me (recommended)**, **Next**.
4. Keep the suggested install folder (it is `C:\Users\<your name>\miniconda3`). **Next**.
5. On the options page, keep the defaults (do **not** tick "Add Miniconda3 to my PATH"). Click **Install**, then **Finish**.
6. Check: press the **Windows key**, type **Anaconda Prompt**, and you should see **Anaconda Prompt (miniconda3)**. Open it. A black window appears with `(base) C:\Users\<your name>>`. This window is where you type every command in this guide. Keep it open.

### A2. Put the pipeline folder in place
1. In the Claude app, open this project's files and download **phase1_pipeline.zip**.
2. In File Explorer, create the folder `C:\thesis` (This PC > Local Disk (C:) > right-click > New > Folder > name it `thesis`).
3. Right-click `phase1_pipeline.zip` > **Extract All…** > set the destination to `C:\thesis` > **Extract**.
4. Check: `C:\thesis\phase1_pipeline` exists and contains `run.py`, `start_dashboard.py`, `environment.yml`, `Start Dashboard (Windows).bat`, and folders `configs`, `dashboard`, `phase1`, `tests`, `tools`.
   (If you see `C:\thesis\phase1_pipeline\phase1_pipeline\...`, move the inner folder up one level.)

### A3. Create the Python environment
In the **Anaconda Prompt**, type each line and press **Enter**:

```bat
cd /d C:\thesis\phase1_pipeline
conda env create -f environment.yml
```

- If you are asked to accept the Terms of Service of the Anaconda channels, type `a` (accept) and Enter, or run the `conda tos accept ...` commands it prints, then repeat the line above.
- This downloads Python 3.11, ffmpeg, PyTorch, openSMILE, Whisper and the dashboard packages. It takes 5–20 minutes. Wait until the prompt comes back.

Then:

```bat
conda activate phase1
python -m pytest -q tests
```

**You should see** the prompt change to `(phase1) C:\thesis\phase1_pipeline>` and the tests end with **`11 passed`**.
If you see `conda : The term 'conda' is not recognized`, you are in a normal Command Prompt or PowerShell: close it and use **Anaconda Prompt**.

### A4. Install OpenFace 2.2.0 (the AU extractor)
1. In your browser, search for **"OpenFace GitHub releases TadasBaltrusaitis"** and open the **Releases** page of `github.com/TadasBaltrusaitis/OpenFace`.
2. Find **OpenFace 2.2.0** and, under *Assets*, download **`OpenFace_2.2.0_win_x64.zip`**.
3. Right-click the zip > **Extract All…** > destination `C:\` > **Extract**. Check that `C:\OpenFace_2.2.0_win_x64\FeatureExtraction.exe` exists. (If the files ended up one level deeper, move the folder so that this exact path exists: it is the path already written in the config.)
4. Download the face models: open the folder `C:\OpenFace_2.2.0_win_x64` in File Explorer, click in the address bar, type `powershell` and press Enter. In the blue window that opens, type:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\download_models.ps1
   ```
   Wait until it finishes (a few hundred MB). Close the blue window.
   (If there is no `download_models.ps1` in the folder, follow the "Model download" page of the OpenFace wiki on GitHub.)
5. Test OpenFace on one MU3D clip. Copy two or three MU3D videos into `C:\thesis\MU3D\Videos` first (see B2 for the full corpus). Then, in the **Anaconda Prompt**:
   ```bat
   mkdir C:\thesis\oftest
   "C:\OpenFace_2.2.0_win_x64\FeatureExtraction.exe" -f "C:\thesis\MU3D\Videos\BF001_1PT.wmv" -out_dir "C:\thesis\oftest" -aus -2Dfp -pose
   ```
   (Use the name of a video you actually have.) **You should see** lines of progress and then `C:\thesis\oftest\BF001_1PT.csv` appears. Open it with Notepad: the first line lists columns such as `confidence, success, x_0 … y_67, AU01_r …`.
   - If Windows says **MSVCP140.dll** or **VCRUNTIME140.dll** is missing: search "Microsoft Visual C++ Redistributable latest supported downloads", install the **x64** version from microsoft.com, and try again.
   - If Windows Defender SmartScreen blocks the exe: **More info > Run anyway**.
   You can delete `C:\thesis\oftest` afterwards.

### A5. Stop the laptop from sleeping during long runs
Settings > System > Power & battery (or Power & sleep) > when plugged in, put your device to sleep after: **Never**. Keep the charger connected while S4 and S8 run.

---

## Part B. Start the dashboard and test it

### B1. Start
Either:
- double-click **`Start Dashboard (Windows).bat`** in `C:\thesis\phase1_pipeline`, or
- in the **Anaconda Prompt**: `cd /d C:\thesis\phase1_pipeline`, `conda activate phase1`, `python start_dashboard.py`.

A window shows `Phase 1 dashboard running at http://127.0.0.1:8765`, and your browser opens that address. **Leave that black window open**: closing it stops the dashboard (and any run in progress; a restarted run skips the clips already finished).
If the browser does not open by itself, type `http://127.0.0.1:8765` in its address bar.
If Windows Firewall asks about Python, you can click **Cancel**: the dashboard only talks to your own computer.

### B2. Test 1: the synthetic smoke test (about 3 minutes; checks everything except OpenFace)
1. Stop the dashboard (click the black window, press **Ctrl+C**), then in the **Anaconda Prompt** (environment `phase1`, folder `C:\thesis\phase1_pipeline`):
   ```bat
   python tools\make_synthetic_corpus.py
   python start_dashboard.py
   ```
2. In the dashboard, the selector at the **top left**: choose **SYNTH · synthetic.yaml**. A red label says "synthetic test data – numbers mean nothing".
3. Left menu **Run pipeline** > the steps box > button **Everything** > **Run selected steps**. The log panel shows S1 … S9; it takes about a minute. All steps should get a green tick.
4. Click through and check each page shows content: **Overview**, **Screening (S6)**, **Results**, **Subgroups**, **Speakers**, **AU frame viewer** (press ▶; a schematic face is drawn over a colour test pattern), **Run history**.
5. **Predict a video** > **Train demo model** (a few seconds) > drag `C:\thesis\phase1_pipeline\data\SYNTH\videos\BF001_2PL.mp4` onto the drop area. After a few seconds a card shows P(deceptive) for each condition.
6. **Export** > **Build export** > **Download .zip**. Open a figure to check.
7. **Pipeline code**: click any file; it opens in the editor. (Don't save changes here yet.)

If all of that works, the dashboard works on your machine.

### B3. Test 2: OpenFace through the dashboard on a few MU3D clips (about 5–10 minutes)
1. Put **four** MU3D videos of one speaker (e.g. `BF001_1PT`, `BF001_2PL`, `BF001_3NT`, `BF001_4NL`, or whatever names you have) in `C:\thesis\MU3D\Videos`, and nothing else for now.
2. Top-left selector: **MU3D · mu3d.yaml**.
3. Left menu **Data**:
   - *Corpus folder*: type `C:\thesis\MU3D\Videos` > **Save folder**. The page lists the 4 files with speaker, race, sex and veracity. The count cards will say "expected 320": that is normal for this test.
   - *Settings*: **Download date** = the day you downloaded MU3D; **OpenFace mode** = **local**; the path field shows `C:/OpenFace_2.2.0_win_x64/FeatureExtraction.exe` (change it only if you installed OpenFace elsewhere); **OpenFace version** = `2.2.0`. Click **Save settings**.
4. Left menu **Overview** > the box *This computer*: every line should have a green tick, including **OpenFace binary**.
5. **Run pipeline** > preset **Extraction** (S1–S5) > **Run selected steps**. Watch the log: S4 runs OpenFace clip by clip (`OpenFace 1 / 4` …). Note how many seconds one clip takes: multiply by 320 to estimate the full run.
6. **AU frame viewer**: choose a clip at the top right, press ▶. You should see the speaker's face with the landmarks, glowing AU regions with labels, the AU bars on the right, and the AU and pitch traces below. Try **Key frames** and **PNG**.
7. **Transcripts** (needs internet the first time): choose model **tiny** (small download, for the test), tick one clip, **Transcribe selected**. When the run ends, click the clip: lines of text appear, and words light up while the video plays. For the real transcripts use **small** or better.

**Do not choose c and g from these 4 clips.** Assignment 8 fixes them from the whole MU3D corpus.

---

## Part C. The full MU3D run

1. Copy all MU3D videos into `C:\thesis\MU3D\Videos` (the four test clips can stay; their outputs are reused).
2. **Data**: the cards should now say 320 clips, 80 speakers, 160 lies, 160 truths, all "matches". If some files "do not match the pattern", tell me the names and I will adjust the pattern.
3. **Run pipeline** > **Extraction** > Run. This is the long OpenFace step (estimate from B3.5; probably several hours). You can close the browser tab meanwhile, but not the black window. If it stops, run it again: finished clips are skipped.
   When done: **Overview** shows S1–S5 green with "320 ok". If S4 or S5 shows failed clips, run **Extraction** again; if they keep failing, send me the log from **Run history**.
4. **Run pipeline** > **Screening** (S6 describe, a minute). Then **Screening (S6)** page: study the heat map and histograms (no labels are used here), click the cell with your chosen c and g, **Save c and g to config**, and write your one-sentence reason in your analysis plan.
5. **Run pipeline** > **Apply + assemble** > Run. Then on **Screening (S6)**: look at the exclusions, and do the **Visual tracking check**: for each of the 20 clips, click its name (opens the frame viewer), check that the landmarks stay on the speaker's face, choose yes/no, then **Save answers**.
6. **Run pipeline** > **Models** (S7, S8, S9), with all four conditions ticked on the right. S8 is long (it trains 1,830 small models); the log shows each finished run and condition. The total time is written to the results afterwards (*Timing*).
7. Look at **Results**, **Subgroups**, **Speakers**.
8. **Gate A**: fix the open items (each has a "fix →" link), then **Freeze plan (run S10)**. Do this before any Phase 2 work.
9. **Export** > **Build export** for the tables and figures of your thesis.
10. Optional: **Predict a video** > **Train demo model**, then drop any video (demo only; not a thesis result).

---

## Part D. Every later time

1. Double-click `Start Dashboard (Windows).bat` (or Anaconda Prompt > `cd /d C:\thesis\phase1_pipeline` > `conda activate phase1` > `python start_dashboard.py`).
2. Work in the browser at `http://127.0.0.1:8765`.
3. When finished, press **Ctrl+C** in the black window, or close it.

All results stay in `C:\thesis\phase1_pipeline\outputs\MU3D\`. Back up that folder (not the videos) to keep your work.

---

## Part E. If something goes wrong

| What you see | What to do |
|---|---|
| Double-clicking the `.bat` says it could not activate "phase1" | Do A3 again in the Anaconda Prompt; then start with the three commands in Part D. |
| `conda` is not recognized | You are not in **Anaconda Prompt**. Open it from the Start menu. |
| Overview shows a red cross at *OpenFace binary* | The path in **Data > Settings** is wrong. In File Explorer, find `FeatureExtraction.exe`, Shift + right-click it > **Copy as path**, paste it into the field (remove the quotes), **Save settings**. |
| S4 fails for every clip | Run the test command in A4.5 on one clip; it shows OpenFace's own error message. |
| The video in the viewer stays black | The first opening of a clip makes a browser copy and takes a few seconds; wait and reload. If still black, check the corpus folder in **Data**. |
| Transcription fails with a download or proxy error | The computer needs internet the first time each Whisper model size is used. |
| "Another run is in progress" | Only one run at a time. Wait, or cancel it in the run panel. |
| Port 8765 already in use | Another dashboard window is still open; close it, or start with `python start_dashboard.py --port 9000`. |
| Anything else | In **Run history**, open the failed run, copy the last 30 lines of the log, and send them to me. |
