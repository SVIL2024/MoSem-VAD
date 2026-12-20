"""MS-AsymLASP: Motion-Semantic Bilateral Propagation and Asymmetric Co-Adaptation.

Implements the five unified exact-float64 methodology components:
  1. MS-FTAP (`ms_bilateral_affinity`, `apply_ms_ftap`):
     Motion-Semantic edge-preserving bilateral graph propagation supporting both
     offline whole-video and strictly causal prefix-exact online streaming.
  2. Asym-MIL (`fit_asym_mil_fp64`):
     Exact IEEE-754 float64 Asymmetric Normal-Only Hybrid MIL solved via L-BFGS-B
     (||grad||_2 < 1e-5), eliminating abnormal-bag background contamination.
  3. Normal-Whitened Physical-Primitive Gate (`NormalWhitenedPriorGate`):
     Taxonomy-free 6-primitive Bank G standardized strictly on normal training
     clips with q95 asymmetric visual-probability suppression.
  4. MLLM-Anchored Relative Motion Surge (`rel_motion_surge`):
     Camera-invariant motion surge anchored by semantic-normal weighting, with
     both offline and prefix-exact causal forms.
  5. Inner-OOF Reliability-Calibrated Fusion (`OOFCRGFusion`):
     Inner K-fold source-group out-of-fold 4-parameter (or 6-parameter with audio)
     constrained L-BFGS-B fusion with train-OOF threshold calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch.nn import functional as F

from mosem_vad.solvers import ProbeFitResult, build_bag_buckets


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _safe_masked_softmax(log_w: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Numerically stable row-wise masked softmax immune to PyTorch 2.4 CUDA float64 -inf bugs (T > 512)."""
    if not allowed.any(dim=-1).all():
        raise ValueError("Each affinity row needs at least one allowed key")
    masked = log_w.masked_fill(~allowed, -torch.inf)
    weights = torch.exp(masked - masked.amax(dim=-1, keepdim=True))
    return weights / weights.sum(dim=-1, keepdim=True)


@torch.no_grad()
def ms_bilateral_affinity(
    z_sem: torch.Tensor,
    z_mot: Optional[torch.Tensor] = None,
    sigma_t: float = 3.0,
    sigma_f: float = 0.45,
    sigma_m: float = 0.55,
    causal: bool = False,
) -> torch.Tensor:
    """Compute row-normalized Motion-Semantic bilateral affinity W in float64.

    Parameters
    ----------
    z_sem : Tensor [T, D_s]
        Whitened semantic (MLLM) clip features.
    z_mot : Tensor [T, D_m], optional
        Whitened 3D motion (VideoMAEv2) clip features. When None, reduces to
        single-stream semantic bilateral affinity.
    sigma_t, sigma_f, sigma_m : float
        Temporal, semantic-cosine, and motion-cosine bandwidths.
    causal : bool
        If True, enforces j <= t (strictly causal online streaming).
    """
    z_s = z_sem.to(dtype=torch.float64)
    t_len = z_s.shape[0]
    u_s = F.normalize(z_s, dim=-1, eps=1e-6)
    d_s = (1.0 - u_s @ u_s.T).clamp_min(0.0)

    pos = torch.arange(t_len, device=z_s.device, dtype=torch.float64)
    dt = pos[:, None] - pos[None, :]
    rad = math.ceil(3.5 * sigma_t)
    allowed = dt.abs() <= rad
    if causal:
        allowed = allowed & (dt >= 0)

    log_w = -dt.square() / (2.0 * sigma_t ** 2) - d_s.square() / (2.0 * sigma_f ** 2)
    if z_mot is not None:
        z_m = z_mot.to(device=z_s.device, dtype=torch.float64)
        u_m = F.normalize(z_m, dim=-1, eps=1e-6)
        d_m = (1.0 - u_m @ u_m.T).clamp_min(0.0)
        log_w = log_w - d_m.square() / (2.0 * sigma_m ** 2)

    return _safe_masked_softmax(log_w, allowed)


@torch.no_grad()
def apply_ms_ftap(
    z_sem: torch.Tensor,
    z_mot: Optional[torch.Tensor] = None,
    sigma_t: float = 3.0,
    sigma_f: float = 0.45,
    sigma_m: float = 0.55,
    causal: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Propagate whitened semantic (and optional motion) states via MS-FTAP and project to hypersphere."""
    w_mat = ms_bilateral_affinity(
        z_sem, z_mot=z_mot, sigma_t=sigma_t, sigma_f=sigma_f, sigma_m=sigma_m, causal=causal
    )
    h_sem = w_mat @ z_sem.to(dtype=torch.float64)
    h_sem = math.sqrt(h_sem.shape[-1]) * F.normalize(h_sem, dim=-1, eps=1e-6)

    h_mot = None
    if z_mot is not None:
        h_mot = w_mat @ z_mot.to(device=z_sem.device, dtype=torch.float64)
        h_mot = math.sqrt(h_mot.shape[-1]) * F.normalize(h_mot, dim=-1, eps=1e-6)
    return h_sem, h_mot, w_mat


@torch.no_grad()
def fit_asym_mil_fp64(
    x_mat: torch.Tensor | np.ndarray,
    vid_lens: Sequence[int],
    vid_labels: Sequence[int],
    eta: float = 0.25,
    tau: float = 2.0,
    lam: float = 0.05,
    tol: float = 1e-5,
    maxiter: int = 1000,
    device: str = "auto",
    *,
    normalize_by_all_clips: bool = False,
) -> ProbeFitResult:
    """Exact IEEE-754 float64 Asymmetric Normal-Only Hybrid MIL via L-BFGS-B.

    Objective:
      L(w, b) = (1 - eta)/N * sum_v BCE(LSE_tau(s_v), y_v)
                + eta/|N_clips| * sum_{v: y_v=0, t} BCE(s_{v,t}, 0)
                + (lam/2) * ||w||_2^2

    Unlike symmetric hybrid MIL, background clips inside positive bags receive zero
    dense positive-label contamination; only normal-video clips receive dense negative
    supervision. The denominator control uses all clips in the dense term only.
    """
    dev = _resolve_device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    xt = (
        x_mat.to(device=dev, dtype=torch.float64)
        if isinstance(x_mat, torch.Tensor)
        else torch.as_tensor(x_mat, device=dev, dtype=torch.float64)
    )
    d = xt.shape[1]
    buckets = build_bag_buckets(vid_lens, vid_labels, device=str(dev))
    idx, mask, flat_idx, log_l, yv_t = (
        buckets["s_idx"],
        buckets["s_msk"],
        buckets["s_idx_flat"],
        buckets["s_logL"],
        buckets["y_short"],
    )
    long_info = buckets["long_info"]
    n_vids = float(buckets["N"])

    y_clip = torch.as_tensor(np.repeat(vid_labels, vid_lens), device=dev, dtype=torch.float64)
    norm_mask = y_clip < 0.5
    n_norm = float(norm_mask.sum().item())
    if n_norm <= 0:
        raise ValueError("Asym-MIL requires at least one normal training clip.")
    dense_weight = eta * (n_norm / len(y_clip)) if normalize_by_all_clips else eta

    def obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        w = torch.as_tensor(theta[:d], device=dev, dtype=torch.float64)
        b = float(theta[d])
        s = xt @ w + b
        s_n = s[norm_mask]
        seg_norm = F.binary_cross_entropy_with_logits(s_n, torch.zeros_like(s_n))

        ds = torch.zeros_like(s)
        ds[norm_mask] = (dense_weight / n_norm) * s_n.sigmoid()

        bag_loss_sum = torch.tensor(0.0, device=dev, dtype=torch.float64)
        if buckets["Ns"] > 0:
            bag_clip = (tau * s[idx]).masked_fill(~mask, -torch.inf)
            lse = bag_clip.logsumexp(dim=1)
            bag = (lse - log_l) / tau
            bag_loss_sum = bag_loss_sum + F.binary_cross_entropy_with_logits(bag, yv_t, reduction="sum")
            wt = (bag_clip - lse[:, None]).exp()
            bg = (1.0 - eta) * (bag.sigmoid() - yv_t) / n_vids
            ds[flat_idx] += (bg[:, None] * wt)[mask]

        for a, c, length, yv in long_info:
            seg = s[a:c]
            lse = (tau * seg).logsumexp(dim=0)
            bag = (lse - math.log(length)) / tau
            yv_s = torch.tensor(yv, device=dev, dtype=torch.float64)
            bag_loss_sum = bag_loss_sum + F.binary_cross_entropy_with_logits(bag, yv_s)
            wt = (tau * seg - lse).exp()
            ds[a:c] += ((1.0 - eta) * (bag.sigmoid() - yv_s) / n_vids) * wt

        bag_loss = bag_loss_sum / n_vids
        val = dense_weight * seg_norm + (1.0 - eta) * bag_loss + 0.5 * lam * w.dot(w)
        grad = torch.cat((xt.T @ ds + lam * w, ds.sum().view(1)))
        return float(val.item()), grad.cpu().numpy()

    res = minimize(
        obj,
        np.zeros(d + 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 0.0, "gtol": 1e-8, "maxcor": 25},
    )
    th = res.x
    _, g = obj(th)
    gn = float(np.linalg.norm(g))
    n_iters = int(res.nit)
    if gn >= tol:
        res2 = minimize(
            obj,
            th,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter + 500, "ftol": 0.0, "gtol": 1e-9, "maxcor": 30},
        )
        th = res2.x
        _, g = obj(th)
        gn = float(np.linalg.norm(g))
        n_iters += int(res2.nit)

    return ProbeFitResult(
        w=th[:-1].astype(np.float64).copy(),
        b=float(th[-1]),
        grad_norm=gn,
        n_iters=n_iters,
        converged=bool(gn < tol),
    )


def causal_denoise_1d(p: torch.Tensor, causal: bool = False) -> torch.Tensor:
    """Normalized 9-tap (offline, sigma=0.4) or 5-tap (causal, sigma=1.0) Gaussian smoothing.

    Matches the zero-padded conv1d smoother used across all benchmarks.
    """
    x = p.to(dtype=torch.float64)
    t_len = x.shape[0]
    if t_len == 0:
        return x
    offsets = torch.arange(-4, 1 if causal else 5, device=x.device, dtype=torch.float64)
    sigma = 1.0 if causal else 0.4
    k = torch.exp(-(offsets ** 2) / (2.0 * sigma ** 2))
    k = k / k.sum()
    padded = F.pad(x.view(1, 1, -1), (4, 0 if causal else 4))
    return F.conv1d(padded, k.view(1, 1, -1)).view(-1)


@dataclass
class NormalWhitenedPriorGate:
    """Normal-whitened 6-primitive Bank G prior + asymmetric q95 suppression gate.

    Fits shrinkage-regularized covariance whitening on normal-training-clip cosines
    against Bank G (6 physical/behavioral primitives), pools with temperature-2.0
    log-sum-exp, standardizes on training clips, and applies the asymmetric gate:
      s_gated = s + gamma * ( up(p, q95) * max(t_g, 0) + p * (1 - p) * min(t_g, 0) )
    where up(p, q95) = max(0, (p - q95) / (1 - q95)) guarantees exact zero positive
    perturbation whenever p <= q95 while permitting smooth normal suppression.
    """

    g_loc: np.ndarray     # [K]
    w_white: np.ndarray   # [K, K]
    gp_mu: float
    gp_sd: float
    q95_vis: float
    gamma: float = 1.5
    tau_g: float = 2.0
    shrinkage: float = 0.20

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        all_raw_feats: Sequence[torch.Tensor],
        all_vis_logits: Sequence[torch.Tensor],
        vid_labels: Sequence[int],
        bank_g_dirs: torch.Tensor,
        gamma: float = 1.5,
        tau_g: float = 2.0,
        shrinkage: float = 0.20,
    ) -> "NormalWhitenedPriorGate":
        """Fit shrinkage whitening on normal clips, train-only pooling stats, and q95 threshold."""
        g_unit = F.normalize(bank_g_dirs.to(dtype=torch.float64), dim=-1, eps=1e-12)
        k_prim = g_unit.shape[0]
        raw_g = []
        for h in all_raw_feats:
            h64 = h.to(device=g_unit.device, dtype=torch.float64)
            u_ln = F.normalize(F.layer_norm(h64, (h64.shape[-1],), eps=1e-5), dim=-1, eps=1e-6)
            raw_g.append(u_ln @ g_unit.T)

        norm_g = torch.cat([g for g, yv in zip(raw_g, vid_labels) if int(yv) == 0], dim=0)
        g_loc = norm_g.mean(dim=0)
        g_c = norm_g - g_loc
        cov = g_c.T @ g_c / max(1, len(norm_g) - 1)
        cov = (1.0 - shrinkage) * cov + (
            shrinkage * cov.diagonal().mean().clamp_min(1e-8) + 1e-8
        ) * torch.eye(k_prim, device=g_unit.device, dtype=torch.float64)
        eig, vecs = torch.linalg.eigh(cov)
        w_white = (vecs * eig.clamp_min(1e-12).rsqrt()) @ vecs.T

        gp_list = [
            torch.logsumexp(tau_g * ((g - g_loc) @ w_white), dim=-1) / tau_g
            - math.log(k_prim) / tau_g
            for g in raw_g
        ]
        gp_sd, gp_mu = torch.std_mean(torch.cat(gp_list), correction=0)
        gp_sd_val = float(gp_sd.clamp_min(1e-6).item())
        gp_mu_val = float(gp_mu.item())

        norm_probs = torch.cat(
            [v.to(dtype=torch.float64).sigmoid() for v, yv in zip(all_vis_logits, vid_labels) if int(yv) == 0],
            dim=0,
        )
        q95 = float(torch.quantile(norm_probs, 0.95).item())
        return cls(
            g_loc=g_loc.cpu().numpy(),
            w_white=w_white.cpu().numpy(),
            gp_mu=gp_mu_val,
            gp_sd=gp_sd_val,
            q95_vis=q95,
            gamma=gamma,
            tau_g=tau_g,
            shrinkage=shrinkage,
        )

    @torch.no_grad()
    def prior_z(
        self,
        raw_feat: torch.Tensor,
        bank_g_dirs: torch.Tensor,
        w_mat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute standardized (and optionally MS-FTAP propagated) Bank G prior z-score."""
        dev = raw_feat.device
        g_unit = F.normalize(bank_g_dirs.to(device=dev, dtype=torch.float64), dim=-1, eps=1e-12)
        k_prim = g_unit.shape[0]
        h64 = raw_feat.to(dtype=torch.float64)
        u_ln = F.normalize(F.layer_norm(h64, (h64.shape[-1],), eps=1e-5), dim=-1, eps=1e-6)
        r_g = u_ln @ g_unit.T
        g_loc = torch.as_tensor(self.g_loc, device=dev, dtype=torch.float64)
        w_white = torch.as_tensor(self.w_white, device=dev, dtype=torch.float64)
        gp = (
            torch.logsumexp(self.tau_g * ((r_g - g_loc) @ w_white), dim=-1) / self.tau_g
            - math.log(k_prim) / self.tau_g
        )
        z_g = (gp - self.gp_mu) / self.gp_sd
        if w_mat is not None:
            z_g = w_mat.to(device=dev, dtype=torch.float64) @ z_g
        return z_g

    @torch.no_grad()
    def apply_gate(self, vis_logit: torch.Tensor, tg: torch.Tensor) -> torch.Tensor:
        """Apply asymmetric q95 suppression gate to visual logits and propagated prior tg."""
        s = vis_logit.to(dtype=torch.float64)
        tg64 = tg.to(device=s.device, dtype=torch.float64)
        p = s.sigmoid()
        up = ((p - self.q95_vis) / max(1e-6, 1.0 - self.q95_vis)).clamp_min(0.0)
        return s + self.gamma * (up * tg64.clamp_min(0.0) + p * (1.0 - p) * tg64.clamp_max(0.0))

    @torch.no_grad()
    def score(
        self,
        raw_feat: torch.Tensor,
        vis_logit: torch.Tensor,
        bank_g_dirs: torch.Tensor,
        w_mat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """End-to-end Bank G normal-whitened scoring and asymmetric q95 gating."""
        tg = self.prior_z(raw_feat, bank_g_dirs, w_mat=w_mat)
        return self.apply_gate(vis_logit, tg)


@torch.no_grad()
def rel_motion_surge(
    s_mot: torch.Tensor,
    s_sem: torch.Tensor,
    causal: bool = False,
) -> torch.Tensor:
    """MLLM-anchored camera-invariant relative motion surge r_mot(t)."""
    sm = s_mot.to(dtype=torch.float64)
    ss = s_sem.detach().to(device=sm.device, dtype=torch.float64)
    if not causal:
        w = (-ss).softmax(dim=0)
        return sm - (w * sm).sum()
    t_len = sm.shape[0]
    pos = torch.arange(t_len, device=sm.device)
    tril = pos[:, None] >= pos[None, :]
    w = _safe_masked_softmax((-ss)[None, :].expand(t_len, t_len), tril)
    return sm - (w @ sm)


def build_inner_group_folds(
    groups: Sequence[str],
    labels: Sequence[int],
    n_splits: int = 4,
) -> List[Tuple[List[int], List[int]]]:
    """Deterministic source-group-disjoint balanced K-fold partition for inner OOF calibration."""
    grouped: Dict[str, List[int]] = {}
    for i, g in enumerate(groups):
        grouped.setdefault(str(g), []).append(i)
    g_items = sorted(
        grouped.items(),
        key=lambda kv: (int(any(labels[i] == 1 for i in kv[1])), len(kv[1]), kv[0]),
        reverse=True,
    )
    k = min(n_splits, len(g_items))
    buckets: List[List[int]] = [[] for _ in range(k)]
    abn_c, tot_c = [0] * k, [0] * k
    for _, idxs in g_items:
        na = sum(int(labels[i] == 1) for i in idxs)
        tgt = min(
            range(k),
            key=lambda f: (abn_c[f], tot_c[f]) if na > 0 else (tot_c[f], abn_c[f]),
        )
        buckets[tgt].extend(idxs)
        abn_c[tgt] += na
        tot_c[tgt] += len(idxs)
    all_set = set(range(len(labels)))
    folds: List[Tuple[List[int], List[int]]] = []
    for f in range(k):
        va = sorted(buckets[f])
        tr = sorted(all_set - set(va))
        if va and tr and len({int(labels[i]) for i in tr}) == 2:
            folds.append((tr, va))
    return folds


@dataclass
class OOFCRGFusion:
    """Inner-OOF Calibrated Reliability-Gated Dual/Tri-Stream Fusion (exact FP64)."""

    w: np.ndarray
    b: float
    mu_s: float
    sd_s: float
    q95_s: float
    mu_m: float
    sd_m: float
    q95_m: float
    mu_r: float
    sd_r: float
    causal: bool = False
    mu_a: Optional[float] = None
    sd_a: Optional[float] = None
    q95_a: Optional[float] = None
    tau99_oof: Optional[float] = None
    converged: bool = True

    def _features_one(
        self,
        ss: torch.Tensor,
        sm: torch.Tensor,
        sa: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ss = ss.to(dtype=torch.float64)
        sm = sm.to(device=ss.device, dtype=torch.float64)
        sr = rel_motion_surge(sm, ss, causal=self.causal)
        zs = (ss - self.mu_s) / self.sd_s
        zm = (sm - self.mu_m) / self.sd_m
        zr = (sr - self.mu_r) / self.sd_r
        es = (zs - self.q95_s).clamp_min(0.0)
        em = (zm - self.q95_m).clamp_min(0.0)
        ag = torch.minimum(es, em)
        cols = [zs, zm, zr, ag]
        if self.mu_a is not None:
            if sa is None:
                raise ValueError("Audio stream score required for 3-modality OOF-CRG model.")
            za = (sa.to(device=ss.device, dtype=torch.float64) - self.mu_a) / self.sd_a
            ea = (za - self.q95_a).clamp_min(0.0)
            cols.extend([za, torch.minimum(torch.maximum(es, em), ea)])
        return torch.stack(cols, dim=-1)

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        oof_sem: Sequence[torch.Tensor],
        oof_mot: Sequence[torch.Tensor],
        vid_labels: Sequence[int],
        causal: bool = False,
        oof_aud: Optional[Sequence[torch.Tensor]] = None,
        device: str = "auto",
        *,
        eta: float = 0.25,
        normalize_by_all_clips: bool = False,
    ) -> "OOFCRGFusion":
        """Fit constrained FP64 OOF-CRG weights via Asym-MIL on inner-OOF stream logits."""
        dev = _resolve_device(device)
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False

        def norm_stats(lst: Sequence[torch.Tensor]) -> Tuple[float, float, float]:
            cat = torch.cat(
                [x.to(device=dev, dtype=torch.float64) for x, yv in zip(lst, vid_labels) if int(yv) == 0]
            )
            mu = float(cat.mean().item())
            sd = float(cat.std(unbiased=False).clamp_min(1e-6).item())
            q95 = float(torch.quantile((cat - mu) / sd, 0.95).item())
            return mu, sd, q95

        mu_s, sd_s, q95_s = norm_stats(oof_sem)
        mu_m, sd_m, q95_m = norm_stats(oof_mot)
        r_oof = [
            rel_motion_surge(sm.to(dev), ss.to(dev), causal=causal)
            for sm, ss in zip(oof_mot, oof_sem)
        ]
        mu_r, sd_r, _ = norm_stats(r_oof)

        has_aud = oof_aud is not None
        mu_a = sd_a = q95_a = None
        if has_aud:
            mu_a, sd_a, q95_a = norm_stats(oof_aud)

        nf = 6 if has_aud else 4
        stub = cls(
            w=np.zeros(nf, dtype=np.float64),
            b=0.0,
            mu_s=mu_s, sd_s=sd_s, q95_s=q95_s,
            mu_m=mu_m, sd_m=sd_m, q95_m=q95_m,
            mu_r=mu_r, sd_r=sd_r,
            causal=causal,
            mu_a=mu_a, sd_a=sd_a, q95_a=q95_a,
        )

        f_oof = [
            stub._features_one(ss.to(dev), sm.to(dev), oof_aud[i].to(dev) if has_aud else None)
            for i, (ss, sm) in enumerate(zip(oof_sem, oof_mot))
        ]
        lens = [len(f) for f in f_oof]
        x_oof = torch.cat(f_oof, dim=0)
        buckets = build_bag_buckets(lens, vid_labels, device=str(dev))
        idx, mask, flat_idx, log_l, yv_t = (
            buckets["s_idx"], buckets["s_msk"], buckets["s_idx_flat"], buckets["s_logL"], buckets["y_short"]
        )
        long_info = buckets["long_info"]
        n_vids = float(buckets["N"])
        y_clip = torch.as_tensor(np.repeat(vid_labels, lens), device=dev, dtype=torch.float64)
        norm_mask = y_clip < 0.5
        n_norm = float(norm_mask.sum().item())
        if n_norm <= 0:
            raise ValueError("OOF-CRG requires at least one normal training clip.")
        tau, lam = 2.0, 0.02
        dense_weight = eta * (n_norm / len(y_clip)) if normalize_by_all_clips else eta

        def obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            w = torch.as_tensor(theta[:nf], device=dev, dtype=torch.float64)
            b = float(theta[nf])
            s = x_oof @ w + b
            s_n = s[norm_mask]
            seg_n = F.binary_cross_entropy_with_logits(s_n, torch.zeros_like(s_n))
            ds = torch.zeros_like(s)
            ds[norm_mask] = (dense_weight / n_norm) * s_n.sigmoid()

            bag_loss_sum = torch.tensor(0.0, device=dev, dtype=torch.float64)
            if buckets["Ns"] > 0:
                bc = (tau * s[idx]).masked_fill(~mask, -torch.inf)
                lse = bc.logsumexp(dim=1)
                bag = (lse - log_l) / tau
                bag_loss_sum = bag_loss_sum + F.binary_cross_entropy_with_logits(bag, yv_t, reduction="sum")
                wt = (bc - lse[:, None]).exp()
                bg = (1.0 - eta) * (bag.sigmoid() - yv_t) / n_vids
                ds[flat_idx] += (bg[:, None] * wt)[mask]

            for a, c, length, yv in long_info:
                seg = s[a:c]
                lse = (tau * seg).logsumexp(dim=0)
                bag = (lse - math.log(length)) / tau
                yv_s = torch.tensor(yv, device=dev, dtype=torch.float64)
                bag_loss_sum = bag_loss_sum + F.binary_cross_entropy_with_logits(bag, yv_s)
                wt = (tau * seg - lse).exp()
                ds[a:c] += ((1.0 - eta) * (bag.sigmoid() - yv_s) / n_vids) * wt

            bl = bag_loss_sum / n_vids
            val = dense_weight * seg_n + (1.0 - eta) * bl + 0.5 * lam * w.dot(w)
            grad = torch.cat((x_oof.T @ ds + lam * w, ds.sum().view(1)))
            return float(val.item()), grad.cpu().numpy()

        bounds = [(0.2, 5.0), (0.0, 5.0), (0.0, 3.0), (0.0, 3.0)]
        init = [1.0, 0.5, 0.25, 0.25]
        if has_aud:
            bounds.extend([(0.0, 4.0), (0.0, 3.0)])
            init.extend([0.4, 0.2])
        bounds.append((-10.0, 10.0))
        init.append(-1.5)

        res = minimize(
            obj,
            np.array(init, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 600, "ftol": 0.0, "gtol": 1e-8},
        )
        if not res.success:
            res = minimize(
                obj,
                res.x,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 1000, "ftol": 0.0, "gtol": 1e-9, "maxcor": 30},
            )
        if not np.isfinite(res.x).all():
            raise RuntimeError(f"OOF-CRG optimization produced non-finite weights: {res.message}")
        stub.w = res.x[:nf].astype(np.float64).copy()
        stub.b = float(res.x[nf])
        stub.converged = bool(res.success)

        norm_probs = []
        w_t = torch.from_numpy(stub.w).to(dev)
        for f_v, yv in zip(f_oof, vid_labels):
            if int(yv) == 0:
                norm_probs.append(causal_denoise_1d((f_v @ w_t + stub.b).sigmoid(), causal=causal))
        stub.tau99_oof = float(torch.quantile(torch.cat(norm_probs), 0.99).item())
        return stub

    @torch.no_grad()
    def predict_logits(
        self,
        ss: torch.Tensor,
        sm: torch.Tensor,
        sa: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        feat = self._features_one(ss, sm, sa)
        w_t = torch.as_tensor(self.w, device=feat.device, dtype=torch.float64)
        return feat @ w_t + self.b

    @torch.no_grad()
    def predict_probs(
        self,
        ss: torch.Tensor,
        sm: torch.Tensor,
        sa: Optional[torch.Tensor] = None,
        denoise: bool = True,
    ) -> torch.Tensor:
        probs = self.predict_logits(ss, sm, sa).sigmoid()
        return causal_denoise_1d(probs, causal=self.causal) if denoise else probs


class OnlineCausalMSAsymLASP:
    """True O(R)-memory stateful step-by-step online causal streaming engine for MS-AsymLASP.

    Maintains only an (R+1)-clip ring buffer (R = ceil(3.5 * sigma_t) = 11),
    an O(1) running log-sum-exp state for causal `rel_motion_surge`, and a 5-tap
    causal Gaussian buffer — avoiding any O(T^2) affinity allocation.
    """

    def __init__(
        self,
        mu_s: torch.Tensor,
        sd_s: torch.Tensor,
        mu_m: torch.Tensor,
        sd_m: torch.Tensor,
        bank_g: torch.Tensor,
        g_loc: torch.Tensor,
        w_white: torch.Tensor,
        gp_mu: float,
        gp_sd: float,
        wsc: torch.Tensor,
        bsc: float,
        q95_m1c: float,
        wmc: torch.Tensor,
        bmc: float,
        crg_w: torch.Tensor,
        crg_b: float,
        crg_stats: Dict[str, float],
        sigma_t_sem: float = 3.0,
        sigma_f_sem: float = 0.45,
        sigma_m_bi: float = 0.55,
        sigma_t_mot: float = 2.0,
        gamma: float = 1.5,
    ) -> None:
        self.dev = mu_s.device
        self.d_s = int(mu_s.numel())
        self.d_m = int(mu_m.numel())
        self.mu_s = mu_s.to(dtype=torch.float64)
        self.sd_s = sd_s.to(dtype=torch.float64)
        self.mu_m = mu_m.to(dtype=torch.float64)
        self.sd_m = sd_m.to(dtype=torch.float64)
        self.bank_g = F.normalize(bank_g.to(device=self.dev, dtype=torch.float64), dim=-1, eps=1e-12)
        self.g_loc = g_loc.to(device=self.dev, dtype=torch.float64)
        self.w_white = w_white.to(device=self.dev, dtype=torch.float64)
        self.gp_mu = float(gp_mu)
        self.gp_sd = float(gp_sd)
        self.wsc = wsc.to(device=self.dev, dtype=torch.float64)
        self.bsc = float(bsc)
        self.q95_m1c = float(q95_m1c)
        self.wmc = wmc.to(device=self.dev, dtype=torch.float64)
        self.bmc = float(bmc)
        self.crg_w = crg_w.to(device=self.dev, dtype=torch.float64)
        self.crg_b = float(crg_b)
        self.st = dict(crg_stats)
        self.sigma_t_sem = float(sigma_t_sem)
        self.sigma_f_sem = float(sigma_f_sem)
        self.sigma_m_bi = float(sigma_m_bi)
        self.sigma_t_mot = float(sigma_t_mot)
        self.gamma = float(gamma)
        self.r_sem = int(math.ceil(3.5 * self.sigma_t_sem))
        self.r_mot = int(math.ceil(3.5 * self.sigma_t_mot))
        offsets = torch.arange(-4, 1, device=self.dev, dtype=torch.float64)
        k = torch.exp(-(offsets ** 2) / (2.0 * 1.0 ** 2))
        self.k_cau = k / k.sum()
        self.reset()

    def reset(self) -> None:
        self.buf_zs: List[torch.Tensor] = []
        self.buf_us: List[torch.Tensor] = []
        self.buf_zm: List[torch.Tensor] = []
        self.buf_um: List[torch.Tensor] = []
        self.buf_gz: List[torch.Tensor] = []
        self.buf_p: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.max_neg_s: float = -math.inf
        self.sum_exp: float = 0.0
        self.sum_exp_sm: float = 0.0

    @torch.no_grad()
    def step(self, x_sem: torch.Tensor, x_mot: torch.Tensor) -> float:
        """Process one incoming 24-frame clip in O(R) time and O(R) memory."""
        xs = x_sem.to(device=self.dev, dtype=torch.float64)
        xm = x_mot.to(device=self.dev, dtype=torch.float64)

        zs = ((xs - self.mu_s) / self.sd_s).clamp(-10.0, 10.0)
        zm = ((xm - self.mu_m) / self.sd_m).clamp(-10.0, 10.0)
        us = F.normalize(zs.unsqueeze(0), dim=-1, eps=1e-6).squeeze(0)
        um = F.normalize(zm.unsqueeze(0), dim=-1, eps=1e-6).squeeze(0)

        u_ln = F.normalize(F.layer_norm(xs.unsqueeze(0), (self.d_s,), eps=1e-5), dim=-1, eps=1e-6).squeeze(0)
        rg = u_ln @ self.bank_g.T
        gw = (rg - self.g_loc) @ self.w_white
        gp = 0.5 * (torch.logsumexp(2.0 * gw, dim=-1) - math.log(self.bank_g.shape[0]))
        gz = (gp - self.gp_mu) / self.gp_sd

        self.buf_zs.append(zs)
        self.buf_us.append(us)
        self.buf_zm.append(zm)
        self.buf_um.append(um)
        self.buf_gz.append(gz)
        if len(self.buf_zs) > self.r_sem + 1:
            self.buf_zs.pop(0)
            self.buf_us.pop(0)
            self.buf_zm.pop(0)
            self.buf_um.pop(0)
            self.buf_gz.pop(0)

        m_len = len(self.buf_zs)
        dt = torch.arange(m_len - 1, -1, -1, device=self.dev, dtype=torch.float64)
        zs_win = torch.stack(self.buf_zs, dim=0)
        us_win = torch.stack(self.buf_us, dim=0)
        zm_win = torch.stack(self.buf_zm, dim=0)
        um_win = torch.stack(self.buf_um, dim=0)
        gz_win = torch.stack(self.buf_gz, dim=0)

        d_sem = (1.0 - (us_win @ us)).clamp_min(0.0)
        d_mot = (1.0 - (um_win @ um)).clamp_min(0.0)
        logw_ms = (
            -(dt ** 2) / (2.0 * self.sigma_t_sem ** 2)
            - (d_sem ** 2) / (2.0 * self.sigma_f_sem ** 2)
            - (d_mot ** 2) / (2.0 * self.sigma_m_bi ** 2)
        )
        w_ms = torch.softmax(logw_ms, dim=0)
        h_s = F.normalize((w_ms @ zs_win).unsqueeze(0), dim=-1, eps=1e-6).squeeze(0) * math.sqrt(self.d_s)
        tg = float((w_ms * gz_win).sum().item())

        k_m = min(m_len, self.r_mot + 1)
        dt_m = dt[-k_m:]
        dm_m = d_mot[-k_m:]
        logw_m = -(dt_m ** 2) / (2.0 * self.sigma_t_mot ** 2) - (dm_m ** 2) / (2.0 * self.sigma_f_sem ** 2)
        w_m = torch.softmax(logw_m, dim=0)
        h_m = F.normalize((w_m @ zm_win[-k_m:]).unsqueeze(0), dim=-1, eps=1e-6).squeeze(0) * math.sqrt(self.d_m)

        s_raw = float((h_s @ self.wsc).item() + self.bsc)
        p_raw = float(expit(s_raw))
        u95 = max(0.0, (p_raw - self.q95_m1c) / max(1.0 - self.q95_m1c, 1e-6))
        s_sem = s_raw + self.gamma * (u95 * max(tg, 0.0) + p_raw * (1.0 - p_raw) * min(tg, 0.0))

        s_mot = float((h_m @ self.wmc).item() + self.bmc)

        a = -s_sem
        if a > self.max_neg_s:
            scale = math.exp(self.max_neg_s - a) if math.isfinite(self.max_neg_s) else 0.0
            self.sum_exp = self.sum_exp * scale + 1.0
            self.sum_exp_sm = self.sum_exp_sm * scale + s_mot
            self.max_neg_s = a
        else:
            e = math.exp(a - self.max_neg_s)
            self.sum_exp += e
            self.sum_exp_sm += e * s_mot
        s_rel = s_mot - (self.sum_exp_sm / self.sum_exp)

        zs_c = (s_sem - self.st["mu_s"]) / self.st["sd_s"]
        zm_c = (s_mot - self.st["mu_m"]) / self.st["sd_m"]
        zr_c = (s_rel - self.st["mu_r"]) / self.st["sd_r"]
        ag_c = min(max(0.0, zs_c - self.st["q95_s"]), max(0.0, zm_c - self.st["q95_m"]))
        feat = torch.tensor([zs_c, zm_c, zr_c, ag_c], device=self.dev, dtype=torch.float64)
        prob = float(expit((feat @ self.crg_w).item() + self.crg_b))

        self.buf_p.append(prob)
        if len(self.buf_p) > 5:
            self.buf_p.pop(0)
        p_t = torch.tensor(self.buf_p, device=self.dev, dtype=torch.float64)
        return float((p_t * self.k_cau).sum().item())


class MSAsymLASPModel:
    """Self-contained MS-AsymLASP inference wrapper backed by a benchmark `.npz` checkpoint."""

    REQUIRED_KEYS = (
        "layer", "mu_s", "sd_s", "mu_m", "sd_m", "bG", "g_loc", "W_g", "gp_mu", "gp_sd",
        "ws_ms", "bs_ms", "q95_m1", "wm", "bm", "wsc", "bsc", "q95_m1c", "wmc", "bmc",
        "crg_off_w", "crg_off_b", "crg_off_norm_stats", "tau99_off",
        "crg_cau_w", "crg_cau_b", "crg_cau_norm_stats", "tau99_cau",
    )

    def __init__(self, payload: Dict[str, np.ndarray], device: str = "cpu") -> None:
        missing = [k for k in self.REQUIRED_KEYS if k not in payload]
        if missing:
            raise KeyError(f"Self-contained MS-AsymLASP checkpoint missing keys: {missing}")
        self.dev = _resolve_device(device)
        self.layer = int(payload["layer"])
        self.mu_s = torch.from_numpy(np.asarray(payload["mu_s"], dtype=np.float64)).to(self.dev)
        self.sd_s = torch.from_numpy(np.asarray(payload["sd_s"], dtype=np.float64)).to(self.dev)
        self.mu_m = torch.from_numpy(np.asarray(payload["mu_m"], dtype=np.float64)).to(self.dev)
        self.sd_m = torch.from_numpy(np.asarray(payload["sd_m"], dtype=np.float64)).to(self.dev)
        self.bG = F.normalize(torch.from_numpy(np.asarray(payload["bG"], dtype=np.float64)).to(self.dev), dim=-1, eps=1e-12)
        self.gate_off = NormalWhitenedPriorGate(
            g_loc=np.asarray(payload["g_loc"], dtype=np.float64),
            w_white=np.asarray(payload["W_g"], dtype=np.float64),
            gp_mu=float(payload["gp_mu"]),
            gp_sd=float(payload["gp_sd"]),
            q95_vis=float(payload["q95_m1"]),
        )
        self.gate_cau = NormalWhitenedPriorGate(
            g_loc=np.asarray(payload["g_loc"], dtype=np.float64),
            w_white=np.asarray(payload["W_g"], dtype=np.float64),
            gp_mu=float(payload["gp_mu"]),
            gp_sd=float(payload["gp_sd"]),
            q95_vis=float(payload["q95_m1c"]),
        )
        self.ws_ms = torch.from_numpy(np.asarray(payload["ws_ms"], dtype=np.float64)).to(self.dev)
        self.bs_ms = float(payload["bs_ms"])
        self.wm = torch.from_numpy(np.asarray(payload["wm"], dtype=np.float64)).to(self.dev)
        self.bm = float(payload["bm"])
        self.wsc = torch.from_numpy(np.asarray(payload["wsc"], dtype=np.float64)).to(self.dev)
        self.bsc = float(payload["bsc"])
        self.wmc = torch.from_numpy(np.asarray(payload["wmc"], dtype=np.float64)).to(self.dev)
        self.bmc = float(payload["bmc"])

        co = np.asarray(payload["crg_off_norm_stats"], dtype=np.float64)
        self.crg_off = OOFCRGFusion(
            w=np.asarray(payload["crg_off_w"], dtype=np.float64),
            b=float(payload["crg_off_b"]),
            mu_s=float(co[0]), sd_s=float(co[1]), q95_s=float(co[2]),
            mu_m=float(co[3]), sd_m=float(co[4]), q95_m=float(co[5]),
            mu_r=float(co[6]), sd_r=float(co[7]),
            causal=False,
            tau99_oof=float(payload["tau99_off"]),
        )
        cc = np.asarray(payload["crg_cau_norm_stats"], dtype=np.float64)
        self.crg_cau = OOFCRGFusion(
            w=np.asarray(payload["crg_cau_w"], dtype=np.float64),
            b=float(payload["crg_cau_b"]),
            mu_s=float(cc[0]), sd_s=float(cc[1]), q95_s=float(cc[2]),
            mu_m=float(cc[3]), sd_m=float(cc[4]), q95_m=float(cc[5]),
            mu_r=float(cc[6]), sd_r=float(cc[7]),
            causal=True,
            tau99_oof=float(payload["tau99_cau"]),
        )
        self.tau99_off = float(payload["tau99_off"])
        self.tau99_cau = float(payload["tau99_cau"])

    @classmethod
    def from_npz(cls, path: str | "Path", device: str = "cpu") -> "MSAsymLASPModel":
        with np.load(path, allow_pickle=False) as z:
            payload = {k: z[k] for k in z.files}
        return cls(payload, device=device)

    @torch.no_grad()
    def predict_offline(self, x_sem: np.ndarray | torch.Tensor, x_mot: np.ndarray | torch.Tensor) -> np.ndarray:
        """Whole-video offline MS-AsymLASP (M4) clip probabilities."""
        xs = torch.as_tensor(x_sem, device=self.dev, dtype=torch.float64)
        xm = torch.as_tensor(x_mot, device=self.dev, dtype=torch.float64)
        zs = ((xs - self.mu_s) / self.sd_s).clamp(-10.0, 10.0)
        zm = ((xm - self.mu_m) / self.sd_m).clamp(-10.0, 10.0)
        wms = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
        wm = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
        hs = F.normalize(wms @ zs, dim=-1, eps=1e-6) * math.sqrt(xs.shape[-1])
        hm = F.normalize(wm @ zm, dim=-1, eps=1e-6) * math.sqrt(xm.shape[-1])
        s_sem = self.gate_off.score(xs, hs @ self.ws_ms + self.bs_ms, self.bG, w_mat=wms)
        s_mot = hm @ self.wm + self.bm
        return self.crg_off.predict_probs(s_sem, s_mot).cpu().numpy()

    def make_online_engine(self) -> OnlineCausalMSAsymLASP:
        """Instantiate an O(R)-memory stateful online causal engine (M5)."""
        return OnlineCausalMSAsymLASP(
            mu_s=self.mu_s, sd_s=self.sd_s, mu_m=self.mu_m, sd_m=self.sd_m,
            bank_g=self.bG,
            g_loc=torch.from_numpy(self.gate_cau.g_loc).to(self.dev),
            w_white=torch.from_numpy(self.gate_cau.w_white).to(self.dev),
            gp_mu=self.gate_cau.gp_mu, gp_sd=self.gate_cau.gp_sd,
            wsc=self.wsc, bsc=self.bsc, q95_m1c=self.gate_cau.q95_vis,
            wmc=self.wmc, bmc=self.bmc,
            crg_w=torch.from_numpy(self.crg_cau.w).to(self.dev), crg_b=self.crg_cau.b,
            crg_stats={
                "mu_s": self.crg_cau.mu_s, "sd_s": self.crg_cau.sd_s, "q95_s": self.crg_cau.q95_s,
                "mu_m": self.crg_cau.mu_m, "sd_m": self.crg_cau.sd_m, "q95_m": self.crg_cau.q95_m,
                "mu_r": self.crg_cau.mu_r, "sd_r": self.crg_cau.sd_r,
            },
        )

    @torch.no_grad()
    def predict_online_causal(self, x_sem: np.ndarray | torch.Tensor, x_mot: np.ndarray | torch.Tensor) -> np.ndarray:
        """Step-by-step O(R) strictly causal online streaming probabilities (M5)."""
        xs = torch.as_tensor(x_sem, device=self.dev, dtype=torch.float64)
        xm = torch.as_tensor(x_mot, device=self.dev, dtype=torch.float64)
        eng = self.make_online_engine()
        return np.array([eng.step(xs[t], xm[t]) for t in range(len(xs))], dtype=np.float64)
