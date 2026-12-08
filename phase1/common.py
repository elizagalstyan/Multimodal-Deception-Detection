"""Shared helpers: configuration, paths, logging, hashing.

Every step reads the same YAML configuration file and writes into
<output_root>/<dataset name>/<step folder>/, so that the outputs of one corpus
never mix with those of another.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

LOG = logging.getLogger("phase1")

# Folder names, one per protocol step (Assignment 8, Table 4).
STEP_DIRS = {
    "s1": "S1_manifest",
    "s2": "S2_metadata",
    "s3": "S3_audio",
    "s4": "S4_openface",
    "s5": "S5_egemaps",
    "s6": "S6_screening",
    "s6b": "S6b_features",
    "s7": "S7_splits",
    "s8": "S8_tuning",
    "s9": "S9_results",
    "s10": "S10_gateA",
}

LIE, TRUTH = 1, 0  # deceptive class is the positive class (A3, Sec. 8)


class PipelineError(RuntimeError):
    """Raised when a step cannot run safely; the message says what to fix."""


class Config(dict):
    """Dictionary with attribute access and path helpers."""

    def __init__(self, data: dict, path: Path):
        super().__init__(data)
        self.path = Path(path).resolve()

    # ------------------------------------------------------------------ paths
    @property
    def name(self) -> str:
        return self["dataset"]["name"]

    def resolve(self, p: str | os.PathLike) -> Path:
        """Resolve a path from the config relative to the config file."""
        p = Path(os.path.expanduser(str(p)))
        return p if p.is_absolute() else (self.path.parent / p).resolve()

    @property
    def data_root(self) -> Path:
        return self.resolve(self["dataset"]["root"])

    @property
    def out_root(self) -> Path:
        return self.resolve(self["output_root"]) / self.name

    def step_dir(self, step: str, create: bool = True) -> Path:
        d = self.out_root / STEP_DIRS[step]
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def get(self, dotted: str, default: Any = None) -> Any:  # type: ignore[override]
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def load_config(path: str | os.PathLike) -> Config:
    path = Path(path)
    if not path.exists():
        raise PipelineError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    for key in ("dataset", "output_root"):
        if key not in data:
            raise PipelineError(f"Config {path} is missing the '{key}' section.")
    return Config(data, path)


def setup_logging(cfg: Config, step: str) -> Path:
    log_dir = cfg.out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"{step}_{stamp}.log"
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(sh)
    root.addHandler(fh)
    root.setLevel(logging.INFO)
    LOG.info("Step %s | dataset=%s | config=%s", step.upper(), cfg.name, cfg.path)
    return log_path


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def require(path: Path, produced_by: str) -> Path:
    if not Path(path).exists():
        raise PipelineError(f"Missing input {path}. Run step {produced_by} first.")
    return Path(path)


def tool_version(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except Exception as exc:  # noqa: BLE001
        return f"unavailable ({exc.__class__.__name__})"


def environment_record() -> dict:
    """Software and hardware identifiers for the reproducibility record (A8, Table 8)."""
    rec = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "ffmpeg": tool_version(["ffmpeg", "-version"]),
    }
    for mod in ("numpy", "pandas", "scipy", "sklearn", "torch", "opensmile", "yaml"):
        try:
            m = __import__(mod)
            rec[mod] = getattr(m, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            rec[mod] = "not installed"
    try:
        import torch

        rec["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            rec["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return rec


def classification_allowed(cfg: Config) -> None:
    """Pilot corpora (e.g. Real-life Trial) may not produce classification results (A8, Table 1)."""
    if not cfg.get("dataset.allow_classification", False):
        raise PipelineError(
            f"Dataset '{cfg.name}' has allow_classification: false. Under the protocol "
            "(Assignment 8, Table 1) this corpus is a pipeline check for S1-S6 only, so no "
            "splits, models or metrics are produced for it."
        )
