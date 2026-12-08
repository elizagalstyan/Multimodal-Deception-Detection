"""Shared helpers for the dashboard: paths, configs, safe YAML edits, hashing."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]          # the phase1_pipeline folder
sys.path.insert(0, str(ROOT))

from phase1.common import STEP_DIRS, Config, load_config  # noqa: E402

CONFIG_DIR = ROOT / "configs"
DASH_DIR = ROOT / "outputs" / "_dashboard"
DASH_DIR.mkdir(parents=True, exist_ok=True)

CONDITION_LABELS = {"au_only": "AU-only", "audio_only": "Audio-only", "late_fusion": "Late fusion",
                    "early_zero": "Zero-lag early fusion"}
# MU3D codes (Lloyd et al., 2019). Other corpora fall back to the raw code.
GROUP_LABELS = {"race": {"B": "Black", "W": "White"}, "sex": {"F": "Female", "M": "Male"}}


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def config_files() -> list[Path]:
    return sorted(p for p in CONFIG_DIR.glob("*.yaml"))


def get_cfg(name: str | None) -> Config:
    files = config_files()
    if not files:
        raise FileNotFoundError("No config files in configs/")
    if not name:
        pref = [p for p in files if p.name == "mu3d.yaml"]
        path = pref[0] if pref else files[0]
    else:
        path = CONFIG_DIR / Path(name).name
    return load_config(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_hashes() -> dict:
    return {p.name: sha256(p) for p in sorted((ROOT / "phase1").glob("*.py"))}


def code_fingerprint() -> str:
    h = hashlib.sha256(json.dumps(code_hashes(), sort_keys=True).encode()).hexdigest()
    return h[:12]


def clean(obj: Any) -> Any:
    """Make pandas / numpy output JSON-safe (NaN -> None)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def df_records(df: pd.DataFrame | None) -> list[dict]:
    if df is None:
        return []
    return clean(df.replace({np.nan: None}).to_dict(orient="records"))


def read_csv(path: Path, **kw) -> pd.DataFrame | None:
    return pd.read_csv(path, **kw) if Path(path).exists() else None


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def step_path(cfg: Config, step: str, *parts: str) -> Path:
    return cfg.out_root / STEP_DIRS[step] / Path(*parts) if parts else cfg.out_root / STEP_DIRS[step]


def group_label(field: str, code: Any) -> str:
    if code is None or (isinstance(code, float) and math.isnan(code)):
        return "unknown"
    return GROUP_LABELS.get(field, {}).get(str(code).upper(), str(code))


# --------------------------------------------------------------------------- YAML editing
def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_fmt(v) for v in value) + "]"
    s = str(value)
    if re.fullmatch(r"[A-Za-z_.][A-Za-z0-9_./:\\-]*", s) and s.lower() not in ("null", "true", "false", "yes", "no", "on", "off"):
        return s
    return json.dumps(s)


def set_yaml_value(path: Path, dotted: str, value: Any) -> Path:
    """Change one scalar/list value in a YAML file while keeping every comment.

    Finds the key by walking the indentation of `a.b.c`, replaces only the value part of that
    line (the trailing comment is kept), backs the old file up, and checks that the result
    still parses and holds the new value.
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    keys = dotted.split(".")
    start, end, indent = 0, len(lines), -1
    target = None
    for depth, key in enumerate(keys):
        found, child = None, None
        for i in range(start, end):
            ln = lines[i]
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            ind = len(ln) - len(ln.lstrip(" "))
            if ind <= indent:
                break
            child = ind if child is None else child
            m = re.match(r"^(\s*)([A-Za-z0-9_]+)\s*:", ln)
            if m and m.group(2) == key and ind == child:
                found = (i, ind)
                break
        if found is None:
            raise KeyError(f"{dotted}: key '{key}' not found in {path.name}")
        i, ind = found
        if depth == len(keys) - 1:
            target = i
        else:
            j = i + 1
            while j < len(lines):
                ln = lines[j]
                if ln.strip() and not ln.lstrip().startswith("#") and len(ln) - len(ln.lstrip(" ")) <= ind:
                    break
                j += 1
            start, end, indent = i + 1, j, ind
    ln = lines[target]
    m = re.match(r"^(\s*[A-Za-z0-9_]+\s*:\s*)(.*?)(\s+#.*)?(\r?\n)?$", ln)
    prefix, _, comment, nl = m.group(1), m.group(2), m.group(3) or "", m.group(4) or "\n"
    if not prefix.endswith(" "):
        prefix += " "
    new_val = _fmt(value)
    lines[target] = f"{prefix}{new_val}" + (f"   {comment.strip()}" if comment else "") + nl
    new_text = "".join(lines)
    data = yaml.safe_load(new_text)
    cur = data
    for k in keys:
        cur = cur[k]
    if cur != value and not (isinstance(value, str) and str(cur) == value):
        raise ValueError(f"Edit of {dotted} did not produce the expected value ({cur!r})")
    backup(path)
    path.write_text(new_text, encoding="utf-8")
    return path


def backup(path: Path) -> Path:
    rel = path.resolve().relative_to(ROOT)
    dst = DASH_DIR / "backups" / stamp() / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dst)
    return dst
