"""Data loading, input construction, the 1D temporal CNN, training and prediction.

One architecture serves every condition (A8, Table 3); only the input channels differ:
  au_only      17 AU intensity series
  audio_only   25 eGeMAPS LLD series
  early_zero   AU and LLD series concatenated frame by frame with tau = 0
  (late fusion is the average of the au_only and audio_only probabilities, no extra model)

The CNN: `len(dilations)` dilated Conv1d layers (kernel k, ReLU, dropout), masked global
average pooling over time, one linear output (logit for "lie"). Its receptive field is
1 + (k - 1) * sum(dilations) frames; the default k = 5, dilations (1, 2, 4) gives 29 frames
= 0.97 s at 30 fps, the "~1 s" model of the protocol.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .common import Config, PipelineError, read_json, require

LOG = logging.getLogger("phase1")
CONDITIONS_TRAINED = ["au_only", "audio_only", "early_zero"]
ALL_CONDITIONS = ["au_only", "audio_only", "late_fusion", "early_zero"]


def conditions_for(cfg) -> tuple[list[str], list[str]]:
    """(conditions to train, conditions to report) for this run.

    `evaluation.conditions` in the config (or `--conditions` on the command line, which the
    dashboard uses) narrows Phase 1 to a subset, e.g. [au_only] for the AU pipeline alone.
    Late fusion averages the two unimodal models, so asking for it trains both of them.
    Default: all four reference conditions, as in Assignment 8.
    """
    want = cfg.get("evaluation.conditions") or ALL_CONDITIONS
    if isinstance(want, str):
        want = [w.strip() for w in want.split(",") if w.strip()]
    bad = [c for c in want if c not in ALL_CONDITIONS]
    if bad:
        raise PipelineError(f"Unknown condition(s) {bad}; choose from {ALL_CONDITIONS}")
    need = set(want) | ({"au_only", "audio_only"} if "late_fusion" in want else set())
    trained = [c for c in CONDITIONS_TRAINED if c in need]
    reported = [c for c in ALL_CONDITIONS if c in need]
    return trained, reported


class TrainingFailure(RuntimeError):
    pass


# --------------------------------------------------------------------------- data
@dataclass
class Corpus:
    index: pd.DataFrame          # clip_id, speaker_id, label, ...
    au: dict                     # clip_id -> [T, 17] untrimmed, aligned
    lld: dict                    # clip_id -> [T, 25]
    trim: int

    def clips_of(self, speakers) -> list[str]:
        s = set(speakers)
        return self.index.loc[self.index["speaker_id"].isin(s), "clip_id"].tolist()

    def labels(self, clips) -> np.ndarray:
        lab = dict(zip(self.index["clip_id"], self.index["label"]))
        return np.array([lab[c] for c in clips], dtype=np.float32)


def load_corpus(cfg: Config) -> Corpus:
    d = cfg.step_dir("s6b", False)
    idx = pd.read_csv(require(d / "feature_index.csv", "s6b"), dtype={"speaker_id": str})
    au, lld = {}, {}
    for cid in idx["clip_id"]:
        z = np.load(d / "clips" / f"{cid}.npz")
        au[cid], lld[cid] = z["au"], z["lld"]
    meta = read_json(d / "feature_names.json")
    return Corpus(idx, au, lld, int(meta["trim_frames"]))


def build_input(corpus: Corpus, cid: str, condition: str, tau: int = 0) -> np.ndarray:
    """[T', C] input after trimming. `tau` shifts the acoustic stream (Phase 2); Phase 1 uses 0.

    Positive tau means the voice follows the face: acoustic frame t + tau is paired with AU
    frame t. Because |tau| <= trim, shifted and unshifted inputs have the same length.
    """
    a, l, k = corpus.au[cid], corpus.lld[cid], corpus.trim
    if abs(tau) > k:
        raise PipelineError(f"|tau|={abs(tau)} exceeds the trimming of {k} frames")
    T = min(len(a), len(l))
    A = a[k:T - k]
    L = l[k + tau:T - k + tau]
    if condition == "au_only":
        return A
    if condition == "audio_only":
        return L
    if condition in ("early_zero", "early_fusion"):
        return np.concatenate([A, L], axis=1)
    raise PipelineError(f"Unknown condition {condition}")


class Standardiser:
    """Per-channel z-scoring with statistics from the TRAINING clips only; NaN -> 0 (train mean)."""

    def fit(self, arrays: list[np.ndarray]):
        X = np.concatenate(arrays, axis=0)
        self.mu = np.nanmean(X, axis=0)
        self.sd = np.nanstd(X, axis=0)
        self.mu = np.where(np.isnan(self.mu), 0.0, self.mu)
        self.sd = np.where(~np.isfinite(self.sd) | (self.sd < 1e-8), 1.0, self.sd)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sd
        return np.nan_to_num(z, nan=0.0).astype(np.float32)


def per_clip_z(x: np.ndarray) -> np.ndarray:
    mu, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
    return np.nan_to_num((x - np.nan_to_num(mu)) / sd, nan=0.0).astype(np.float32)


def prepare(corpus: Corpus, train_clips, test_clips, condition: str, norm: str, tau: int = 0):
    Xtr = [build_input(corpus, c, condition, tau) for c in train_clips]
    Xte = [build_input(corpus, c, condition, tau) for c in test_clips]
    if norm == "per_clip":
        return [per_clip_z(x) for x in Xtr], [per_clip_z(x) for x in Xte]
    st = Standardiser().fit(Xtr)
    return [st.transform(x) for x in Xtr], [st.transform(x) for x in Xte]


# --------------------------------------------------------------------------- model
def _torch():
    try:
        import torch
        return torch
    except ImportError as exc:
        raise PipelineError("PyTorch is not installed: pip install torch") from exc


def receptive_field(kernel: int, dilations) -> int:
    return 1 + (kernel - 1) * int(sum(dilations))


def make_model(in_ch: int, channels: int, kernel: int, dilations, dropout: float):
    torch = _torch()
    nn = torch.nn

    class TemporalCNN(nn.Module):
        def __init__(self):
            super().__init__()
            layers, prev = [], in_ch
            for d in dilations:
                layers += [nn.Conv1d(prev, channels, kernel, dilation=d, padding=d * (kernel - 1) // 2),
                           nn.ReLU(), nn.Dropout(dropout)]
                prev = channels
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(channels, 1)

        def forward(self, x, mask):           # x [B, C, T], mask [B, T]
            h = self.body(x)                   # [B, H, T]
            m = mask.unsqueeze(1)
            pooled = (h * m).sum(-1) / m.sum(-1).clamp(min=1.0)
            return self.head(pooled).squeeze(-1)

    return TemporalCNN()


def _batch(arrs, crop, rng, torch, train=True):
    lens = [len(a) for a in arrs]
    L = min(max(lens), crop) if train else max(lens)
    C = arrs[0].shape[1]
    x = np.zeros((len(arrs), C, L), dtype=np.float32)
    m = np.zeros((len(arrs), L), dtype=np.float32)
    for i, a in enumerate(arrs):
        if train and len(a) > L:
            s = int(rng.integers(0, len(a) - L + 1))
            a = a[s:s + L]
        x[i, :, :len(a)] = a.T
        m[i, :len(a)] = 1.0
    return torch.from_numpy(x), torch.from_numpy(m)


def train_model(Xtr, ytr, params: dict, model_cfg: dict, seed: int, device: str = "cpu"):
    """Train one CNN on (Xtr, ytr); returns (model, rng). Used by fit_predict and the demo model."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(Xtr[0].shape[1], int(params["channels"]), int(model_cfg.get("kernel_size", 5)),
                       tuple(model_cfg.get("dilations", (1, 2, 4))), float(params["dropout"])).to(device)
    n_pos = float(ytr.sum())
    n_neg = float(len(ytr) - n_pos)
    pos_weight = torch.tensor([n_neg / n_pos if n_pos > 0 else 1.0], device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)   # class-weighted loss
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    crop = int(model_cfg.get("train_crop_frames", 300))
    bs = int(params["batch_size"])
    y = torch.from_numpy(ytr.astype(np.float32))
    for _ in range(int(params["epochs"])):
        model.train()
        order = rng.permutation(len(Xtr))
        for b in range(0, len(order), bs):
            ids = order[b:b + bs]
            x, m = _batch([Xtr[i] for i in ids], crop, rng, torch)
            logit = model(x.to(device), m.to(device))
            loss = loss_fn(logit, y[ids].to(device))
            if not torch.isfinite(loss):
                raise TrainingFailure("non-finite loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model, rng


def predict_probs(model, Xte, model_cfg: dict, rng=None, device: str = "cpu") -> np.ndarray:
    """P(lie) for every [T, C] array in Xte (full clip, no cropping)."""
    torch = _torch()
    rng = rng if rng is not None else np.random.default_rng(0)
    crop = int(model_cfg.get("train_crop_frames", 300))
    model.eval()
    probs = []
    with torch.no_grad():
        for a in Xte:
            x, m = _batch([a], crop, rng, torch, train=False)
            probs.append(float(torch.sigmoid(model(x.to(device), m.to(device)))[0]))
    p = np.array(probs)
    if not np.all(np.isfinite(p)):
        raise TrainingFailure("non-finite predictions")
    return p


def fit_predict(Xtr, ytr, Xte, params: dict, model_cfg: dict, seed: int, device: str = "cpu"):
    """Train on (Xtr, ytr) and return P(lie) for every array in Xte, plus fit seconds."""
    t0 = time.perf_counter()
    model, rng = train_model(Xtr, ytr, params, model_cfg, seed, device)
    p = predict_probs(model, Xte, model_cfg, rng, device)
    return p, time.perf_counter() - t0


# --------------------------------------------------------------------------- search space
def sample_configs(cfg: Config) -> list[dict]:
    """The candidate configurations, drawn ONCE with one seed and shared by every condition
    and run (A8: no condition receives a more favourable search)."""
    sp = cfg.get("tuning.space")
    n = int(cfg.get("tuning.n_configs", 20))
    rng = np.random.default_rng(int(cfg.get("tuning.seed", 2026)))
    out = []
    for i in range(n):
        c = {"config_id": i}
        for name, spec in sp.items():
            kind = spec["type"]
            if kind == "choice":
                c[name] = spec["values"][int(rng.integers(len(spec["values"])))]
            elif kind == "loguniform":
                c[name] = float(math.exp(rng.uniform(math.log(spec["low"]), math.log(spec["high"]))))
            elif kind == "uniform":
                c[name] = float(rng.uniform(spec["low"], spec["high"]))
            else:
                raise PipelineError(f"Unknown search-space type {kind}")
        out.append(c)
    return out


def device_of(cfg: Config) -> str:
    want = cfg.get("training.device", "auto")
    torch = _torch()
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return want


def set_threads(cfg: Config) -> None:
    n = cfg.get("training.torch_threads")
    if n:
        _torch().set_num_threads(int(n))
