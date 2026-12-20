"""Frame-pair, operating-point and boundary measures for matched controls."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
def _expand_frames(clip_scores: Sequence[np.ndarray], spans_list: Sequence[np.ndarray]) -> List[np.ndarray]:
    return [np.repeat(np.asarray(cs, dtype=np.float64), np.asarray(sp, dtype=np.int64)) for cs, sp in zip(clip_scores, spans_list)]


def _clip_labels_from_mask_spans(y: np.ndarray, sp: np.ndarray) -> np.ndarray:
    ends = np.cumsum(np.asarray(sp, dtype=np.int64))
    starts = np.concatenate(([0], ends[:-1]))
    return np.array([int(y[a:b].max()) if b > a else 0 for a, b in zip(starts, ends)], dtype=np.uint8)


def compute_within_auc_per_video(
    clip_scores: Sequence[np.ndarray],
    masks_list: Sequence[np.ndarray],
    spans_list: Sequence[List[Tuple[int, int]]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (valid_mask, per_video_within_auc) for all videos."""
    fr = _expand_frames(clip_scores, spans_list)
    n = len(fr)
    valid = np.zeros(n, dtype=bool)
    aucs = np.full(n, np.nan, dtype=np.float64)
    for i, (s, y) in enumerate(zip(fr, masks_list)):
        if len(y) > 0 and 0 < int(y.sum()) < len(y):
            valid[i] = True
            aucs[i] = float(roc_auc_score(y, s) * 100.0)
    return valid, aucs


def paired_within_bootstrap(
    scores_a: Sequence[np.ndarray],
    scores_b: Sequence[np.ndarray],
    masks_list: Sequence[np.ndarray],
    spans_list: Sequence[List[Tuple[int, int]]],
    groups_list: Sequence[str],
    n_boot: int = 1000,
    seed: int = 20261201,
) -> Dict[str, object]:
    """Exact 1,000-draw source-cluster paired bootstrap for Within-Video AUC (pp)."""
    va, aa = compute_within_auc_per_video(scores_a, masks_list, spans_list)
    vb, ab = compute_within_auc_per_video(scores_b, masks_list, spans_list)
    assert np.array_equal(va, vb)
    mixed_idx = np.where(va)[0]
    obs_a = float(np.mean(aa[mixed_idx]))
    obs_b = float(np.mean(ab[mixed_idx]))
    obs_delta = obs_a - obs_b

    grp_map: Dict[str, List[int]] = {}
    for i in mixed_idx:
        grp_map.setdefault(str(groups_list[i]), []).append(int(i))
    gkeys = sorted(grp_map.keys())
    g_sum_a = np.array([sum(aa[i] for i in grp_map[g]) for g in gkeys], dtype=np.float64)
    g_sum_b = np.array([sum(ab[i] for i in grp_map[g]) for g in gkeys], dtype=np.float64)
    g_cnt = np.array([len(grp_map[g]) for g in gkeys], dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_g = len(gkeys)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        c = g_cnt[draw].sum()
        deltas[b] = (g_sum_a[draw].sum() - g_sum_b[draw].sum()) / c
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    return {
        "a": obs_a,
        "b": obs_b,
        "delta": obs_delta,
        "ci95": [lo, hi],
        "n_mixed_videos": int(len(mixed_idx)),
        "n_mixed_groups": int(n_g),
    }


def _exact_concordance_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact rank-based AUC between positive array and negative array (with 0.5 tie credit)."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return float("nan")
    neg_sorted = np.sort(neg_scores)
    lt = np.searchsorted(neg_sorted, pos_scores, side="left")
    le = np.searchsorted(neg_sorted, pos_scores, side="right")
    return float((lt.sum() + 0.5 * (le - lt).sum()) / (len(pos_scores) * len(neg_scores)) * 100.0)


def decompose_pooled_auc_pairs(
    clip_scores: Sequence[np.ndarray],
    masks_list: Sequence[np.ndarray],
    spans_list: Sequence[List[Tuple[int, int]]],
) -> Dict[str, float]:
    """Exact mathematical decomposition of Pooled Frame ROC-AUC into 3 disjoint pair sets:
       (1) Within-video (pos, neg) pairs in the same anomalous video
       (2) Cross-video (pos in abn video, neg in normal-only video) pairs
       (3) Cross-video (pos in abn video, neg BG in DIFFERENT anomalous video) pairs.
    """
    fr = _expand_frames(clip_scores, spans_list)
    all_y = np.concatenate(masks_list)
    all_s = np.concatenate(fr)
    pooled_auc = float(roc_auc_score(all_y, all_s) * 100.0)

    abn_pos_list, abn_neg_list, norm_neg_list = [], [], []
    within_pairs = 0
    within_conc = 0.0
    for s, y in zip(fr, masks_list):
        ym = y > 0
        if ym.any():
            ps = s[ym]
            ns = s[~ym]
            abn_pos_list.append(ps)
            abn_neg_list.append(ns)
            if len(ns) > 0:
                p_cnt = len(ps) * len(ns)
                within_pairs += p_cnt
                within_conc += (_exact_concordance_auc(ps, ns) / 100.0) * p_cnt
        else:
            norm_neg_list.append(s)

    all_pos = np.concatenate(abn_pos_list)
    all_norm_neg = np.concatenate(norm_neg_list) if norm_neg_list else np.zeros(0, dtype=np.float64)
    all_abn_neg = np.concatenate([a for a in abn_neg_list if len(a) > 0]) if any(len(a) > 0 for a in abn_neg_list) else np.zeros(0, dtype=np.float64)

    n_pos = len(all_pos)
    n_norm_neg = len(all_norm_neg)
    n_abn_neg = len(all_abn_neg)
    total_pairs = n_pos * (n_norm_neg + n_abn_neg)
    cross_norm_pairs = n_pos * n_norm_neg
    cross_abnbg_pairs = n_pos * n_abn_neg - within_pairs

    auc_within_pairs = (within_conc / within_pairs * 100.0) if within_pairs > 0 else float("nan")
    auc_cross_norm = _exact_concordance_auc(all_pos, all_norm_neg)

    # All (pos, abn_neg) pairs = within_pairs + cross_abnbg_pairs
    all_abn_pairs = n_pos * n_abn_neg
    auc_all_abn = _exact_concordance_auc(all_pos, all_abn_neg) if all_abn_pairs > 0 else float("nan")
    all_abn_conc = (auc_all_abn / 100.0) * all_abn_pairs if all_abn_pairs > 0 else 0.0
    cross_abnbg_conc = all_abn_conc - within_conc
    auc_cross_abnbg = (cross_abnbg_conc / cross_abnbg_pairs * 100.0) if cross_abnbg_pairs > 0 else float("nan")

    w_within = within_pairs / total_pairs
    w_cross_norm = cross_norm_pairs / total_pairs
    w_cross_abnbg = cross_abnbg_pairs / total_pairs
    recon = (
        w_within * (auc_within_pairs if not math.isnan(auc_within_pairs) else 0.0)
        + w_cross_norm * (auc_cross_norm if not math.isnan(auc_cross_norm) else 0.0)
        + w_cross_abnbg * (auc_cross_abnbg if not math.isnan(auc_cross_abnbg) else 0.0)
    )
    return {
        "pooled_auc": pooled_auc,
        "reconstructed_auc": float(recon),
        "recon_abs_err": float(abs(pooled_auc - recon)),
        "within_pair_weight_pct": float(w_within * 100.0),
        "within_pair_auc": float(auc_within_pairs),
        "cross_norm_pair_weight_pct": float(w_cross_norm * 100.0),
        "cross_norm_pair_auc": float(auc_cross_norm),
        "cross_abnbg_pair_weight_pct": float(w_cross_abnbg * 100.0),
        "cross_abnbg_pair_auc": float(auc_cross_abnbg),
    }


def compute_boundary_zone_auc(
    clip_scores: Sequence[np.ndarray],
    masks_list: Sequence[np.ndarray],
    spans_list: Sequence[List[Tuple[int, int]]],
    radius_clips: int = 3,
) -> float:
    """Mean per-video AUC restricted to clips within +/- radius_clips of any onset/offset transition."""
    aucs = []
    for cs, y, sp in zip(clip_scores, masks_list, spans_list):
        if len(y) == 0 or int(y.sum()) == 0 or int(y.sum()) == len(y):
            continue
        clip_y = _clip_labels_from_mask_spans(y, sp)
        if clip_y.sum() == 0 or clip_y.sum() == len(clip_y):
            continue
        diff = np.where(clip_y[1:] != clip_y[:-1])[0]
        if len(diff) == 0:
            continue
        keep = np.zeros(len(clip_y), dtype=bool)
        for d in diff:
            lo = max(0, d - radius_clips + 1)
            hi = min(len(clip_y), d + radius_clips + 1)
            keep[lo:hi] = True
        sub_y = clip_y[keep]
        if 0 < sub_y.sum() < len(sub_y):
            aucs.append(float(roc_auc_score(sub_y, cs[keep]) * 100.0))
    return float(np.mean(aucs)) if aucs else float("nan")


def compute_equal_operating_points(
    clip_scores: Sequence[np.ndarray],
    masks_list: Sequence[np.ndarray],
    spans_list: Sequence[List[Tuple[int, int]]],
    tau99: Optional[float] = None,
) -> Dict[str, object]:
    """Compute matched operating points:
       - vFAR & frame-FPR at equal anomalous-frame recall fRec in {70%, 80%, 85%, 90%}
       - fRec & event-detection-delay at equal normal-video vFAR in {5%, 10%}
       - Event first-alarm detection delay at tau99.
    """
    fr = _expand_frames(clip_scores, spans_list)
    pos_frames = np.concatenate([s[y > 0] for s, y in zip(fr, masks_list) if (y > 0).any()])
    neg_frames_norm = np.concatenate([s for s, y in zip(fr, masks_list) if not (y > 0).any()])
    norm_vid_max = np.array([float(np.max(cs)) for cs, y in zip(clip_scores, masks_list) if not (y > 0).any()], dtype=np.float64)

    def eval_at_tau(tau: float) -> Dict[str, float]:
        frec = float((pos_frames >= tau).mean() * 100.0)
        vfar = float((norm_vid_max >= tau).mean() * 100.0)
        nfpr = float((neg_frames_norm >= tau).mean() * 100.0)
        # Event-level first-alarm delay (in 24-frame clips from event onset clip)
        delays = []
        n_events = 0
        n_det = 0
        for cs, y, sp in zip(clip_scores, masks_list, spans_list):
            if not (y > 0).any():
                continue
            cy = _clip_labels_from_mask_spans(y, sp)
            # Find contiguous positive segments
            in_ev = False
            st = 0
            for idx_c in range(len(cy) + 1):
                val = int(cy[idx_c]) if idx_c < len(cy) else 0
                if val == 1 and not in_ev:
                    in_ev = True
                    st = idx_c
                elif val == 0 and in_ev:
                    in_ev = False
                    en = idx_c
                    n_events += 1
                    hits = np.where(cs[st:en] >= tau)[0]
                    if len(hits) > 0:
                        n_det += 1
                        delays.append(int(hits[0]))
        return {
            "tau": float(tau),
            "fRec": frec,
            "vFAR": vfar,
            "norm_frame_FPR": nfpr,
            "event_recall": float(n_det / max(n_events, 1) * 100.0),
            "mean_delay_clips": float(np.mean(delays)) if delays else float("nan"),
            "median_delay_clips": float(np.median(delays)) if delays else float("nan"),
        }

    at_frec = {}
    for target_rec in (70, 80, 85, 90):
        # Smallest threshold giving >= target_rec (i.e. quantile at 1 - target_rec/100)
        tau = float(np.quantile(pos_frames, 1.0 - target_rec / 100.0))
        at_frec[f"fRec_{target_rec}"] = eval_at_tau(tau)

    at_vfar = {}
    for target_vfar in (5, 10):
        # Threshold giving <= target_vfar normal-video false alarm rate
        tau = float(np.quantile(norm_vid_max, 1.0 - target_vfar / 100.0)) + 1e-12
        at_vfar[f"vFAR_{target_vfar}"] = eval_at_tau(tau)

    out: Dict[str, object] = {"at_equal_fRec": at_frec, "at_equal_vFAR": at_vfar}
    if tau99 is not None:
        out["at_tau99"] = eval_at_tau(float(tau99))
    return out
