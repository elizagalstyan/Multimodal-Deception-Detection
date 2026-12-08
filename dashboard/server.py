"""Phase 1 dashboard: a local web app around run.py.

Start it with   python start_dashboard.py   (opens http://127.0.0.1:8765 in your browser).
The server listens on 127.0.0.1 only, so the MU3D videos never leave this computer.
"""
from __future__ import annotations

import difflib
import json
import shutil
import traceback
from pathlib import Path

import yaml
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import analysis, export, jobs, media
from .core import (DASH_DIR, ROOT, backup, clean, config_files, get_cfg, group_label, now, read_json,
                   set_yaml_value)

app = FastAPI(title="Phase 1 dashboard")
STATIC = Path(__file__).resolve().parent / "static"


@app.exception_handler(Exception)
async def _err(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
    traceback.print_exc()
    return JSONResponse({"error": f"{exc.__class__.__name__}: {exc}"}, status_code=500)


def _cfg(cfg: str | None):
    try:
        return get_cfg(cfg)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc))


# --------------------------------------------------------------------------- configs / overview
@app.get("/api/configs")
def configs():
    out = []
    for p in config_files():
        try:
            d = yaml.safe_load(p.read_text(encoding="utf-8"))
            out.append({"file": p.name, "dataset": d["dataset"]["name"], "role": d["dataset"].get("role"),
                        "classification": d["dataset"].get("allow_classification")})
        except Exception as exc:  # noqa: BLE001
            out.append({"file": p.name, "error": str(exc)})
    return out


@app.get("/api/overview")
def overview(cfg: str | None = None):
    c = _cfg(cfg)
    o = analysis.overview(c)
    o["last_run"] = next(iter(jobs.list_jobs(1)), None)
    return o


@app.get("/api/env")
def env(cfg: str | None = None):
    return analysis.environment(_cfg(cfg))


@app.post("/api/config/set")
async def config_set(request: Request, cfg: str | None = None):
    c = _cfg(cfg)
    body = await request.json()
    changed = []
    for key, value in body.items():
        try:
            set_yaml_value(c.path, key, value)
            changed.append(key)
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc))
    return {"changed": changed, "gate_a": analysis.gate_a(get_cfg(c.path.name))["summary"]}


# --------------------------------------------------------------------------- data
@app.get("/api/data")
def data(cfg: str | None = None):
    return analysis.scan_data(_cfg(cfg))


@app.post("/api/data/upload")
async def data_upload(cfg: str | None = None, files: list[UploadFile] = File(...)):
    c = _cfg(cfg)
    root = c.data_root
    root.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        name = Path(f.filename or "upload").name
        dst = root / name
        with open(dst, "wb") as out:
            shutil.copyfileobj(f.file, out, length=1 << 20)
        saved.append(name)
    return {"saved": saved, "folder": str(root)}


# --------------------------------------------------------------------------- jobs
@app.post("/api/jobs")
async def job_start(request: Request, cfg: str | None = None):
    c = _cfg(cfg)
    body = await request.json()
    steps = body.get("steps") or []
    if not steps:
        raise HTTPException(400, "No steps selected.")
    try:
        return jobs.start(c.path, steps, body.get("label") or "Pipeline run", body.get("kind", "pipeline"))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.get("/api/jobs")
def job_list():
    return jobs.list_jobs()


@app.get("/api/jobs/{jid}")
def job_get(jid: str, offset: int = 0):
    j = jobs.load(jid)
    if not j:
        raise HTTPException(404, "No such run")
    txt, pos = jobs.log_text(jid, offset)
    return {"job": j, "log": txt, "offset": pos}


@app.post("/api/jobs/{jid}/cancel")
def job_cancel(jid: str):
    return {"cancelled": jobs.cancel(jid)}


# --------------------------------------------------------------------------- views
@app.get("/api/screening")
def screening(cfg: str | None = None):
    return analysis.screening(_cfg(cfg))


@app.post("/api/screening/visual")
async def screening_visual(request: Request, cfg: str | None = None):
    analysis.save_visual(_cfg(cfg), (await request.json())["answers"])
    return {"ok": True}


@app.get("/api/results")
def results(cfg: str | None = None):
    return analysis.results(_cfg(cfg))


@app.get("/api/fairness")
def fairness(cfg: str | None = None):
    return analysis.fairness(_cfg(cfg))


@app.get("/api/speakers")
def speakers(cfg: str | None = None):
    return analysis.speakers(_cfg(cfg))


@app.get("/api/gatea")
def gatea(cfg: str | None = None):
    return analysis.gate_a(_cfg(cfg))


# --------------------------------------------------------------------------- clips / media
@app.get("/api/clips")
def clips(cfg: str | None = None):
    return media.clip_list(_cfg(cfg))


@app.get("/api/clip/{cid}/tracks")
def clip_tracks(cid: str, cfg: str | None = None, source: str = "corpus"):
    return media.tracks(_cfg(cfg), cid, source)


@app.get("/api/clip/{cid}/video")
def clip_video(cid: str, cfg: str | None = None, source: str = "corpus"):
    try:
        p = media.playback_copy(_cfg(cfg), cid, source)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/clip/{cid}/frame/{index}")
def clip_frame(cid: str, index: int, cfg: str | None = None, source: str = "corpus"):
    return Response(media.frame_jpeg(_cfg(cfg), cid, index, source), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=3600"})


# --------------------------------------------------------------------------- transcripts
@app.get("/api/transcripts")
def transcripts(cfg: str | None = None):
    c = _cfg(cfg)
    d = c.out_root / "transcripts"
    out = []
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        t = read_json(p)
        out.append({"clip_id": p.stem, "model": t.get("model"), "language": t.get("language"),
                    "n_segments": len(t.get("segments", [])),
                    "text": " ".join(s["text"] for s in t.get("segments", []))[:400]})
    return out


@app.get("/api/transcript/{cid}")
def transcript(cid: str, cfg: str | None = None):
    t = read_json(_cfg(cfg).out_root / "transcripts" / f"{cid}.json")
    if t is None:
        raise HTTPException(404, "No transcript yet")
    return t


# --------------------------------------------------------------------------- predict (demo)
@app.post("/api/predict/upload")
async def predict_upload(cfg: str | None = None, file: UploadFile = File(...)):
    c = _cfg(cfg)
    if not (c.out_root / "demo_model" / "meta.json").exists():
        raise HTTPException(400, "Train the demo model first (it needs S8 results).")
    name = Path(file.filename or "video").name
    work = c.out_root / "demo_predictions" / Path(name).stem
    if work.exists():
        shutil.rmtree(work)
    (work / "_input").mkdir(parents=True)
    dst = work / "_input" / name
    with open(dst, "wb") as out:
        shutil.copyfileobj(file.file, out, length=1 << 20)
    try:
        job = jobs.start(c.path, [{"step": "predict", "args": {"video": str(dst), "out": str(work)}}],
                         f"Predict {name}", "predict")
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    return {"job": job, "clip_id": work.name}


@app.get("/api/predict/list")
def predict_list(cfg: str | None = None):
    from phase1 import demo_model
    c = _cfg(cfg)
    d = c.out_root / "demo_predictions"
    cp = analysis.clip_predictions(c)
    out = []
    for w in sorted(d.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True) if d.exists() else []:
        if not w.is_dir():
            continue
        res = read_json(w / "prediction.json")
        parsed = demo_model.parse_name(c, w.name)
        for k in ("race", "sex"):
            if parsed.get(k):
                parsed[k] = group_label(k, parsed[k])
        held = None
        if cp is not None and w.name in set(cp["clip_id"]):
            held = clean(cp[cp["clip_id"] == w.name][["condition", "mean_prob", "majority_pred",
                                                       "share_correct", "n_test_runs"]].to_dict(orient="records"))
        out.append({"clip_id": w.name, "result": res, "quality": read_json(w / "quality.json"),
                    "parsed": parsed, "in_demo_training": demo_model.in_training_set(c, w.name),
                    "held_out": held, "status": "done" if res else "pending",
                    "input_video": next((str(f) for f in sorted((w / "_input").glob("*"))), None)})
    meta = read_json(c.out_root / "demo_model" / "meta.json")
    return {"model": {k: meta[k] for k in ("created_utc", "n_clips", "n_speakers", "conditions", "disclaimer")} if meta else None,
            "items": out}


# --------------------------------------------------------------------------- code editor
EDITABLE = ["run.py", "phase1/*.py", "configs/*.yaml", "configs/*.csv", "tools/*.py", "tests/*.py",
            "RUN_GUIDE.md", "README.md", "DASHBOARD_GUIDE.md"]


def _safe(path: str) -> Path:
    p = (ROOT / path).resolve()
    if ROOT not in p.parents and p != ROOT:
        raise HTTPException(400, "Path outside the pipeline folder")
    if not any(p.match(str(ROOT / pat)) for pat in EDITABLE):
        raise HTTPException(403, "This file is not editable from the dashboard")
    return p


@app.get("/api/code/tree")
def code_tree():
    files = []
    for pat in EDITABLE:
        for p in sorted(ROOT.glob(pat)):
            files.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"), "size": p.stat().st_size})
    return files


@app.get("/api/code/file")
def code_file(path: str):
    p = _safe(path)
    return {"path": path, "content": p.read_text(encoding="utf-8")}


def _check(p: Path, content: str) -> str | None:
    if p.suffix == ".py":
        try:
            compile(content, str(p), "exec")
        except SyntaxError as exc:
            return f"Python syntax error on line {exc.lineno}: {exc.msg}"
    if p.suffix == ".yaml":
        try:
            yaml.safe_load(content)
        except yaml.YAMLError as exc:
            return f"YAML error: {exc}"
    return None


@app.post("/api/code/diff")
async def code_diff(request: Request):
    b = await request.json()
    p = _safe(b["path"])
    old = p.read_text(encoding="utf-8").splitlines(keepends=True)
    new = b["content"].splitlines(keepends=True)
    diff = "".join(difflib.unified_diff(old, new, f"a/{b['path']}", f"b/{b['path']}"))
    return {"diff": diff, "error": _check(p, b["content"])}


@app.post("/api/code/save")
async def code_save(request: Request, cfg: str | None = None):
    b = await request.json()
    p = _safe(b["path"])
    err = _check(p, b["content"])
    if err:
        raise HTTPException(400, err)
    bk = backup(p)
    p.write_text(b["content"], encoding="utf-8")
    log = DASH_DIR / "code_changes.jsonl"
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": now(), "path": b["path"], "backup": str(bk.relative_to(ROOT))}) + "\n")
    ga = analysis.gate_a(_cfg(cfg))
    return {"saved": b["path"], "backup": str(bk.relative_to(ROOT)), "gate_a": ga["summary"],
            "integrity": ga["integrity"]}


@app.get("/api/code/history")
def code_history(path: str | None = None):
    log = DASH_DIR / "code_changes.jsonl"
    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()] if log.exists() else []
    return [r for r in rows if path is None or r["path"] == path][::-1]


@app.post("/api/code/restore")
async def code_restore(request: Request):
    b = await request.json()
    p = _safe(b["path"])
    src = (ROOT / b["backup"]).resolve()
    if DASH_DIR.resolve() not in src.parents or not src.exists():
        raise HTTPException(400, "Backup not found")
    backup(p)
    shutil.copy2(src, p)
    return {"restored": b["path"]}


# --------------------------------------------------------------------------- export + files
@app.post("/api/export")
def do_export(cfg: str | None = None):
    return export.build(_cfg(cfg))


@app.get("/api/file")
def get_file(path: str, download: bool = False):
    p = Path(path)
    p = (p if p.is_absolute() else ROOT / p).resolve()
    allowed = [(ROOT / "outputs").resolve()]
    for c in config_files():
        try:
            allowed.append(get_cfg(c.name).out_root.resolve().parent)
        except Exception:  # noqa: BLE001
            pass
    if not any(a == p or a in p.parents for a in allowed) or not p.is_file():
        raise HTTPException(404, "File not available")
    return FileResponse(p, filename=p.name if download else None)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
