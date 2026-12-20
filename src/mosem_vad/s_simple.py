"""Train-only Shortcut-Resistant Layer Selection (S_simple) & Variance Geometry.

Computes strictly train-only layer selection scores using training videos alone:
  1. Temporal variance fraction:
       T_temp(l) = 1 - BtwnVarFrac(l) = sigma_temp^2(l) / (sigma_btwn^2(l) + sigma_temp^2(l))
     where hidden states are parameter-free layer-normalized (LN_0, eps=1e-5).
  2. Generic Bank-D video separation (top-quartile clip cosine pooling):
       Z_vid(l) = max(0, 2 * ROC_AUC(y_vid, Top25_t(z_score(cos(LN_0(h_{v,t}^(l)), d_D^(l))))) - 1)
     where Top25_t averages the top ceil(T_v / 4) clip scores per video.
  3. Composite train-only selection score:
       S_simple(l) = T_temp(l) * Z_vid(l)

The released training replay retains all 12 archived layer choices.
The selector works on the arrays supplied by the caller and has no file I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class LayerScore:
    layer: int
    btwn_var_frac: float
    t_temp: float
    vid_auc: float
    z_vid: float
    s_simple: float


def ln0_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Parameter-free LayerNorm (zero mean, unit variance along last dim) in float64."""
    arr = np.asarray(x, dtype=np.float64)
    mu = arr.mean(axis=-1, keepdims=True)
    var = ((arr - mu) ** 2).mean(axis=-1, keepdims=True)
    return (arr - mu) / np.sqrt(var + eps)


def between_video_variance_fraction(
    videos: Sequence[np.ndarray],
    layer_idx: int,
    eps: float = 1e-5,
) -> Tuple[float, float, float]:
    """Compute (btwn_var_frac, sigma_btwn^2, sigma_temp^2) for a single layer.

    Parameters
    ----------
    videos : sequence of ndarray
        Each element has shape [T_v, L, D] (or [T_v, D] if layer_idx == -1).
    layer_idx : int
        Index along axis 1; pass -1 if each video is already [T_v, D].
    eps : float
        LayerNorm variance floor (default 1e-5, matching PyTorch F.layer_norm).
    """
    normed = [
        ln0_np(v if layer_idx < 0 else v[:, layer_idx, :], eps=eps)
        for v in videos
    ]
    lens = np.array([len(h) for h in normed], dtype=np.float64)
    total_t = float(lens.sum())
    if total_t <= 0:
        raise ValueError("Empty video collection.")

    means = np.stack([h.mean(axis=0) for h in normed], axis=0)  # [V, D]
    global_mean = (means * lens[:, None]).sum(axis=0) / total_t

    btwn_num = float(np.sum(lens * np.sum((means - global_mean[None, :]) ** 2, axis=1)))
    temp_num = float(
        sum(np.sum((h - m[None, :]) ** 2) for h, m in zip(normed, means))
    )
    sig_btwn = max(0.0, btwn_num / total_t)
    sig_temp = max(0.0, temp_num / total_t)
    denom = sig_btwn + sig_temp
    btwn_frac = sig_btwn / max(denom, 1e-12) if denom > 0 else 0.0
    return float(btwn_frac), float(sig_btwn), float(sig_temp)


def top25_pool(scores_1d: np.ndarray) -> float:
    """Mean of the top ceil(T / 4) clip scores in a video (matches Eq. 4 & benchmark prelock)."""
    arr = np.asarray(scores_1d, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Cannot pool empty clip score sequence.")
    q = max(1, int(np.ceil(arr.size / 4.0)))
    return float(np.sort(arr)[-q:].mean())


def compute_s_simple_scores(
    train_videos: Sequence[np.ndarray],
    train_labels: Sequence[int],
    bank_d_dirs: np.ndarray,
    layer_ids: Sequence[int],
    eps: float = 1e-5,
) -> Tuple[int, List[LayerScore]]:
    """Rank candidate layers using strictly train-only S_simple(l) = T_temp(l) * Z_vid(l).

    Matches the exact benchmark pre-lock executor:
      - LN_0 (eps=1e-5) + L2 unit normalization of clip states and Bank-D unit directions
      - Global train-clip z-score standardization per layer
      - Per-video Top-25% mean pooling: ceil(T_v / 4) highest clips per video
      - Ties broken deterministically by smaller layer index (used for layer selection).
    """
    y = np.asarray(train_labels, dtype=np.int64)
    if len(y) != len(train_videos) or len(np.unique(y)) < 2:
        raise ValueError("train_labels must match train_videos and contain both classes.")
    dirs = np.asarray(bank_d_dirs, dtype=np.float64)
    if dirs.shape[0] != len(layer_ids):
        raise ValueError("bank_d_dirs first axis must match len(layer_ids).")

    results: List[LayerScore] = []
    for li, lid in enumerate(layer_ids):
        btwn_frac, sig_btwn, sig_temp = between_video_variance_fraction(train_videos, li, eps=eps)
        t_temp = sig_temp / max(sig_btwn + sig_temp, 1e-12)

        d_vec = dirs[li]
        d_norm = float(np.linalg.norm(d_vec))
        d_unit = d_vec / max(d_norm, 1e-12)

        raw_pieces: List[np.ndarray] = []
        lengths: List[int] = []
        for v in train_videos:
            h = ln0_np(v[:, li, :], eps=eps)
            h_norm = np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-12)
            raw_pieces.append((h / h_norm) @ d_unit)
            lengths.append(int(h.shape[0]))

        all_raw = np.concatenate(raw_pieces, axis=0)
        loc = float(all_raw.mean())
        scale = float(max(all_raw.std(), 1e-12))
        cal_all = (all_raw - loc) / scale
        cal_pieces = np.split(cal_all, np.cumsum(lengths)[:-1])

        vid_scores = np.array([top25_pool(a) for a in cal_pieces], dtype=np.float64)
        vid_auc = float(roc_auc_score(y, vid_scores))
        z_vid = float(max(0.0, 2.0 * vid_auc - 1.0))
        s_simple = float(t_temp * z_vid)
        results.append(
            LayerScore(
                layer=int(lid),
                btwn_var_frac=btwn_frac,
                t_temp=t_temp,
                vid_auc=vid_auc,
                z_vid=z_vid,
                s_simple=s_simple,
            )
        )

    best = sorted(results, key=lambda r: (-r.s_simple, r.layer))[0]
    return best.layer, results
