"""Source-unit matched prevalence AP and rank metrics for a sealed audit."""
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

@dataclass(frozen=True)
class Video:
    group: str
    label: np.ndarray
    scores: dict
    video_label: int

def rank_endpoints(videos, key, tau99):
    y = np.concatenate([v.label for v in videos])
    scores = np.concatenate([v.scores[key] for v in videos])
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    within = [roc_auc_score(v.label, v.scores[key]) for v in videos
              if v.label.min() < v.label.max()]
    normal = [bool(np.max(v.scores[key]) >= tau99) for v in videos if not v.video_label]
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "within_video_auc": float(np.mean(within)) if within else None,
        "tpr_fpr_01": float(tpr[fpr <= 0.01].max()) if len(tpr) else None,
        "tpr_fpr_05": float(tpr[fpr <= 0.05].max()) if len(tpr) else None,
        "normal_video_far_t99": float(np.mean(normal)) if normal else None,
    }

class SourceSlice:
    def __init__(self, videos, full, control):
        groups = sorted({v.group for v in videos})
        lookup = {g: i for i, g in enumerate(groups)}
        assert len(groups) >= 2
        idx = np.concatenate([np.full(len(v.label), lookup[v.group], np.int32) for v in videos])
        labels = np.concatenate([np.asarray(v.label, dtype=np.uint8) for v in videos])
        assert np.isin(labels, [0, 1]).all()
        self.groups = groups
        self.pos = np.bincount(idx, weights=labels, minlength=len(groups)).astype(np.int64)
        self.size = np.bincount(idx, minlength=len(groups))
        self.ranks = []
        for key in (full, control):
            x = np.concatenate([v.scores[key] for v in videos])
            assert x.shape == labels.shape and np.isfinite(x).all()
            order = np.argsort(-x, kind="stable")
            starts = np.r_[0, np.flatnonzero(x[order][1:] != x[order][:-1]) + 1]
            self.ranks.append((idx[order], labels[order], starts))

    def matched_draws(self, rng, count, target, tolerance, max_attempts):
        # Bernoulli subsampling with mean target obtained by thinning sources
        # on the overrepresented side. Visibly off-target draws are rejected.
        residual = self.pos - target * self.size
        higher, lower = residual > 0, residual < 0
        if not (higher.any() and lower.any()):
            prevalence = self.pos.sum() / self.size.sum()
            if abs(prevalence - target) <= tolerance:
                return [(np.ones(len(self.size), bool), float(prevalence))] * count, count
            raise ValueError("Common target prevalence requires positive weight on both sides.")
        hi_weight = residual[higher].sum()
        lo_weight = -residual[lower].sum()
        keep = np.ones(len(residual))
        if hi_weight > lo_weight:
            keep[higher] = lo_weight / hi_weight
        else:
            keep[lower] = hi_weight / lo_weight
        draws = []
        for attempt in range(1, max_attempts + 1):
            selected = rng.random(len(keep)) < keep
            if selected.sum() < 2:
                continue
            p = float(self.pos[selected].sum() / self.size[selected].sum())
            if abs(p - target) <= tolerance:
                draws.append((selected, p))
                if len(draws) == count:
                    return draws, attempt
        raise ValueError(f"Only {len(draws)}/{count} source-level subsets met prevalence tolerance.")

    def aps(self, selected):
        values = []
        for indices, labels, starts in self.ranks:
            included = selected[indices]
            pos = np.add.reduceat(included & (labels == 1), starts, dtype=np.int64)
            tot = np.add.reduceat(included, starts, dtype=np.int64)
            cp, ct = pos.cumsum(), tot.cumsum()
            precision = cp / np.maximum(ct, 1)
            values.append(float(pos @ precision / cp[-1]))
        return np.asarray(values)

def audit(a, b, *, full="full", control="base", target=0.2, tolerance=0.005,
          repetitions=1000, seed=20261201):
    if not (0 < tolerance < target < 1 - tolerance) or repetitions < 1:
        raise ValueError("Invalid target, tolerance, or repetition count.")
    rng = np.random.default_rng(seed)
    x, y = SourceSlice(a, full, control), SourceSlice(b, full, control)
    if not set(x.groups).isdisjoint(y.groups):
        raise ValueError("Both slices must contain separate source groups.")
    samples, attempts = [], []
    for data in (x, y):
        accepted, tries = data.matched_draws(rng, repetitions, target, tolerance, 150 * repetitions)
        attempts.append(tries)
        counts = np.asarray([s.sum() for s, _ in accepted])
        ps = np.asarray([p for _, p in accepted])
        ap = np.stack([data.aps(s) for s, _ in accepted])
        samples.append((ap, ps, counts))
    diff = np.diff(samples[0][0], axis=1).ravel() - np.diff(samples[1][0], axis=1).ravel()
    return {
        "comparison": "gain_B_minus_gain_A", "target": target, "tolerance": tolerance,
        "repetitions": repetitions, "attempts": attempts,
        "matched": [{"ap_full": float(ap[:, 0].mean()), "ap_control": float(ap[:, 1].mean()),
                     "source_count": [int(n.min()), int(n.max())],
                     "prevalence_mean": float(p.mean()),
                     "prevalence_min_max": [float(p.min()), float(p.max())],
                     "prevalence_max_abs_error": float(np.abs(p - target).max())}
                    for ap, p, n in samples],
        "delta_ap": float(diff.mean()), "ci95": np.quantile(diff, [0.025, 0.975]).tolist(),
        "scope": "Distribution under source-group prevalence-matched subsampling; other covariates may differ.",
    }
