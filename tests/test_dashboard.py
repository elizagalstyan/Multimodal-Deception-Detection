"""Tests of the dashboard helpers that do not need a running server. Run:  python -m pytest -q tests"""
import shutil
from pathlib import Path

import yaml

from phase1.models import conditions_for
from phase1.transcribe import _srt_time, write_outputs


def test_conditions_subset_and_late_fusion():
    tr, rep = conditions_for(_Cfg(["late_fusion"]))
    assert tr == ["au_only", "audio_only"] and rep == ["au_only", "audio_only", "late_fusion"]
    tr, rep = conditions_for(_Cfg(None))
    assert rep == ["au_only", "audio_only", "late_fusion", "early_zero"]


class _Cfg(dict):
    def __init__(self, conds):
        super().__init__()
        self.conds = conds

    def get(self, key, default=None):
        return self.conds if key == "evaluation.conditions" else default


def test_srt_and_text(tmp_path):
    res = {"segments": [{"start": 0.0, "end": 1.5, "text": "Hello there.", "words": []},
                        {"start": 61.25, "end": 62.0, "text": "Bye.", "words": []}]}
    write_outputs(tmp_path, "X", res)
    assert (tmp_path / "X.txt").read_text().strip() == "Hello there. Bye."
    srt = (tmp_path / "X.srt").read_text()
    assert "00:01:01,250 --> 00:01:02,000" in srt
    assert _srt_time(3600.5) == "01:00:00,500"


def test_yaml_edit_keeps_comments(tmp_path):
    from dashboard.core import set_yaml_value, ROOT
    src = ROOT / "configs" / "mu3d.yaml"
    p = ROOT / "configs" / "_pytest_tmp.yaml"
    shutil.copy(src, p)
    try:
        set_yaml_value(p, "screening.confidence_threshold", 0.85)
        set_yaml_value(p, "tool_versions.openface", "2.2.0")
        set_yaml_value(p, "openface.mode", "local")
        set_yaml_value(p, "dataset.download_date", "2026-11-12")
        d = yaml.safe_load(p.read_text())
        assert d["screening"]["confidence_threshold"] == 0.85
        assert d["tool_versions"]["openface"] == "2.2.0"
        assert d["openface"]["mode"] == "local"
        assert d["dataset"]["download_date"] == "2026-11-12"      # stays a string, not a date
        assert "label-blind" in p.read_text()                     # comments kept
    finally:
        p.unlink()
