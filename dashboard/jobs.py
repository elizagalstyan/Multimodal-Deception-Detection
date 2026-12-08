"""Background jobs: every pipeline action runs `python run.py ...` in a subprocess.

The dashboard never re-implements a protocol step; it only starts run.py, captures its log,
and records the run (time, config hash, code fingerprint, exit code) for the run history.
Runs are stored in outputs/_dashboard/runs/<run id>/ (job.json + log.txt).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from .core import DASH_DIR, ROOT, code_fingerprint, now, sha256

RUNS = DASH_DIR / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
_lock = threading.Lock()
_procs: dict[str, subprocess.Popen] = {}
_live: set[str] = set()   # jobs whose worker thread is alive in this dashboard process
_cancel: set[str] = set()
# On Windows a file cannot be replaced while another thread has it open, so every read and
# write of a job.json goes through this lock (and a short retry for antivirus/indexer locks).
_io = threading.RLock()

PROGRESS_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
STEP_NAMES = {
    "s1": "S1 manifest", "s2": "S2 metadata", "s3": "S3 audio", "s4": "S4 OpenFace AUs", "s5": "S5 eGeMAPS",
    "s6": "S6 screening", "s6b": "S6b feature assembly", "s7": "S7 splits", "s8": "S8 tuning",
    "s9": "S9 train + evaluate", "s10": "S10 Gate A", "demo_train": "Train demo model",
    "predict": "Predict single video", "transcribe": "Transcribe",
}


def _job_path(jid: str) -> Path:
    return RUNS / jid / "job.json"


def load(jid: str) -> dict | None:
    p = _job_path(jid)
    return _read(p) if p.exists() else None


def _read(p: Path) -> dict:
    with _io:
        for attempt in range(20):
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except PermissionError:
                time.sleep(0.05 * (attempt + 1))
        return json.loads(p.read_text(encoding="utf-8"))


def _save(job: dict) -> None:
    p = _job_path(job["id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with _io:
        tmp.write_text(json.dumps(job, indent=2), encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(tmp, p)
                return
            except PermissionError:
                time.sleep(0.05 * (attempt + 1))
        os.replace(tmp, p)


def list_jobs(limit: int = 200) -> list[dict]:
    jobs = []
    for p in sorted(RUNS.glob("*/job.json"), reverse=True)[:limit]:
        try:
            j = _read(p)
        except Exception:  # noqa: BLE001
            continue
        if j.get("status") == "running" and j["id"] not in _live:
            j["status"] = "interrupted"       # the dashboard was restarted while it ran
            _save(j)
        jobs.append(j)
    return jobs


def active() -> dict | None:
    for j in list_jobs(20):
        if j["status"] in ("running", "queued"):
            return j
    return None


def step_label(step: dict) -> str:
    s = step["step"]
    name = STEP_NAMES.get(s, s.upper())
    if s == "s6":
        name += f" ({step.get('args', {}).get('mode', 'describe')})"
    if step.get("args", {}).get("conditions"):
        name += f" [{step['args']['conditions']}]"
    return name


def _command(cfg_path: Path, step: dict) -> list[str]:
    cmd = [sys.executable, "-u", str(ROOT / "run.py"), "--config", str(cfg_path), step["step"]]
    for k, v in (step.get("args") or {}).items():
        if v is None or v is False or v == "":
            continue
        flag = "--" + k.replace("_", "-")
        cmd += [flag] if v is True else [flag, str(v)]
    return cmd


def start(cfg_path: Path, steps: list[dict], label: str, kind: str = "pipeline") -> dict:
    with _lock:
        a = active()
        if a:
            raise RuntimeError(f"Another run is in progress ({a['label']}). Wait for it or cancel it.")
        jid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        job = {"id": jid, "label": label, "kind": kind, "config": cfg_path.name,
               "config_sha256": sha256(cfg_path), "code_fingerprint": code_fingerprint(),
               "steps": [{**s, "label": step_label(s), "status": "pending", "returncode": None,
                          "started": None, "finished": None, "command": " ".join(_command(cfg_path, s))}
                         for s in steps],
               "status": "running", "created": now(), "finished": None, "current": 0,
               "progress": {"done": 0, "total": 0}}
        _live.add(jid)
        _save(job)
        t = threading.Thread(target=_worker, args=(job, cfg_path), daemon=True)
        t.start()
        return job


def _worker(job: dict, cfg_path: Path) -> None:
    try:
        _run_steps(job, cfg_path)
    except Exception as exc:  # noqa: BLE001  never leave a job marked "running"
        import traceback
        try:
            with open(RUNS / job["id"] / "log.txt", "a", encoding="utf-8") as log:
                log.write("\nDashboard error:\n" + traceback.format_exc())
        except OSError:
            pass
        job["status"], job["finished"] = "failed", now()
        job["error"] = f"{exc.__class__.__name__}: {exc}"
        try:
            _save(job)
        except OSError:
            pass
    finally:
        _live.discard(job["id"])


def _run_steps(job: dict, cfg_path: Path) -> None:
    log_path = RUNS / job["id"] / "log.txt"
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    ok = True
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        for i, step in enumerate(job["steps"]):
            if job["id"] in _cancel:
                step["status"] = "skipped"
                continue
            job["current"] = i
            step["status"], step["started"] = "running", now()
            job["progress"] = {"done": 0, "total": 0}
            _save(job)
            log.write(f"\n===== {step['label']} =====\n$ {step['command']}\n")
            log.flush()
            try:
                proc = subprocess.Popen(_command(cfg_path, step), cwd=str(ROOT), stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                        errors="replace", env=env, bufsize=1)
            except OSError as exc:
                log.write(f"Could not start: {exc}\n")
                step["status"], ok = "failed", False
                break
            _procs[job["id"]] = proc
            last_save = 0.0
            for line in proc.stdout:  # type: ignore[union-attr]
                log.write(line)
                log.flush()
                m = PROGRESS_RE.search(line)
                if m and ("OpenFace" in line or "eGeMAPS" in line or "transcript" in line):
                    job["progress"] = {"done": int(m.group(1)), "total": int(m.group(2))}
                elif "best config" in line or re.search(r"\brun \d+ \| AU|\brun \d+ \| Audio|\brun \d+ \| Zero", line):
                    job["progress"] = {"done": job["progress"]["done"] + 1, "total": 0, "unit": "fits"}
                if time.time() - last_save > 1.0:
                    _save(job)
                    last_save = time.time()
            rc = proc.wait()
            _procs.pop(job["id"], None)
            step["returncode"], step["finished"] = rc, now()
            if job["id"] in _cancel:
                step["status"], ok = "cancelled", False
            elif rc == 0:
                step["status"] = "ok"
            else:
                step["status"], ok = "failed", False
            _save(job)
            if not ok:
                for s in job["steps"][i + 1:]:
                    s["status"] = "skipped"
                break
    job["status"] = "cancelled" if job["id"] in _cancel else ("ok" if ok else "failed")
    job["finished"] = now()
    _cancel.discard(job["id"])
    _save(job)


def cancel(jid: str) -> bool:
    _cancel.add(jid)
    p = _procs.get(jid)
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
        return True
    return False


def log_text(jid: str, offset: int = 0) -> tuple[str, int]:
    p = RUNS / jid / "log.txt"
    if not p.exists():
        return "", 0
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        fh.seek(offset)
        txt = fh.read()
        return txt, fh.tell()
