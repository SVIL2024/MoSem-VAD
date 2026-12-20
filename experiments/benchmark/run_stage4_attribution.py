"""Refit the same-encoder controls with the released benchmark kernels.

The symmetric-loss and reduced-fusion ablations retain the archived objective and
controls. The full fusion uses the same implementation as the released cells.
"""
from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import sys
import time
from typing import Dict, List

import numpy as np
from scipy.optimize import minimize
import torch
from torch.nn import functional as F

from mosem_vad import solvers
from mosem_vad.ms_asymlasp import rel_motion_surge
from run_stage4_correction import write_json, write_npz

def fit_sym_mil_fp64_wrapper(X: torch.Tensor, lens: List[int], y_vid: np.ndarray, eta=0.25, tau=2.0, lam=0.05):
    buckets = solvers.build_bag_buckets(lens, y_vid, device=str(X.device))
    y_flat = torch.as_tensor(np.repeat(y_vid, lens), device=DEVICE, dtype=torch.float64)
    fit = solvers.fit_hybrid_mil_fp64(X, y_flat, buckets, eta=eta, tau=tau, lam=lam, tol=1e-5)
    return torch.from_numpy(fit.w).to(DEVICE), float(fit.b), float(fit.grad_norm)


def fit_oof_crg_custom(
    oof_sem: List[torch.Tensor],
    oof_mot: List[torch.Tensor],
    y_tr: np.ndarray,
    mode: str = "full",
    sym_loss: bool = False,
    causal: bool = False,
):
    """Unified OOF-CRG variants for strict same-backbone attribution:
       mode in {'simple_avg', 'convex_opt', 'no_relmot', 'no_consensus', 'full'}.
    """
    def norm_stats(lst):
        cat = torch.cat([x for x, yv in zip(lst, y_tr) if yv == 0])
        mu = cat.mean()
        sd = cat.std(unbiased=False).clamp_min(1e-6)
        q95 = float(torch.quantile((cat - mu) / sd, 0.95).item())
        return mu, sd, q95

    mu_s, sd_s, q95_s = norm_stats(oof_sem)
    mu_m, sd_m, q95_m = norm_stats(oof_mot)
    r_oof = [rel_motion_surge(sm, ss, causal=causal) for sm, ss in zip(oof_mot, oof_sem)]
    mu_r, sd_r, _ = norm_stats(r_oof)

    def make_one(ss, sm):
        sr = rel_motion_surge(sm, ss, causal=causal)
        zs = (ss - mu_s) / sd_s
        zm = (sm - mu_m) / sd_m
        zr = (sr - mu_r) / sd_r
        es = (zs - q95_s).clamp_min(0.0)
        em = (zm - q95_m).clamp_min(0.0)
        ag = torch.minimum(es, em)
        if mode in ("simple_avg", "convex_opt"):
            return torch.stack([zs, zm], dim=-1)
        if mode == "no_relmot":
            return torch.stack([zs, zm, ag], dim=-1)
        if mode == "no_consensus":
            return torch.stack([zs, zm, zr], dim=-1)
        return torch.stack([zs, zm, zr, ag], dim=-1)

    F_oof = [make_one(ss, sm) for ss, sm in zip(oof_sem, oof_mot)]
    nf = F_oof[0].shape[-1]
    lens = [len(f) for f in F_oof]
    if max(lens) > 16:
        raise ValueError("Attribution controls expect the original sparse training bags.")
    X_oof = torch.cat(F_oof, dim=0)
    buckets = solvers.build_bag_buckets(lens, y_tr, device=str(oof_sem[0].device))
    idx, mask, flat_idx, logL, yv_t = (
        buckets["s_idx"], buckets["s_msk"], buckets["s_idx_flat"], buckets["s_logL"], buckets["y_short"]
    )
    y_clip = torch.as_tensor(np.repeat(y_tr, lens), device=DEVICE, dtype=torch.float64)
    norm_mask = y_clip < 0.5
    n_norm = float(norm_mask.sum().item())
    n_all = float(len(y_clip))
    tau, eta, lam = 2.0, 0.25, 0.02

    if mode == "simple_avg":
        # Fit scalar scale + bias on 0.5*(zs + zm) only (0 relative weight tuning)
        z_avg = 0.5 * (X_oof[:, 0] + X_oof[:, 1])
        w_opt = torch.tensor([0.5, 0.5], device=DEVICE, dtype=torch.float64)
        # Keep logit calibration cleanly via 1-param bias for fair tau99, note rank metrics invariant to affine!
        def obj_b(theta):
            s = theta[0] * z_avg + theta[1]
            s_n = s[norm_mask]
            seg = F.binary_cross_entropy_with_logits(s_n, torch.zeros_like(s_n))
            bc = (tau * s[idx]).masked_fill(~mask, -torch.inf)
            lse = bc.logsumexp(1)
            bag = (lse - logL) / tau
            bl = F.binary_cross_entropy_with_logits(bag, yv_t)
            val = eta * seg + (1.0 - eta) * bl
            ds = torch.zeros_like(s)
            ds[norm_mask] = (eta / n_norm) * s_n.sigmoid()
            wt = (bc - lse[:, None]).exp()
            bg = (1.0 - eta) * (bag.sigmoid() - yv_t) / len(yv_t)
            ds[flat_idx] += (bg[:, None] * wt)[mask]
            return float(val), np.array([float((z_avg * ds).sum()), float(ds.sum())], dtype=np.float64)
        res = minimize(obj_b, np.array([1.5, -1.5], dtype=np.float64), method="L-BFGS-B", jac=True, bounds=[(0.1, 10.0), (-10.0, 10.0)])
        sc_a, b_opt = float(res.x[0]), float(res.x[1])
        w_opt = torch.tensor([0.5 * sc_a, 0.5 * sc_a], device=DEVICE, dtype=torch.float64)
        return (lambda ss, sm: make_one(ss, sm) @ w_opt + b_opt), {"w": w_opt.tolist(), "b": b_opt}

    @torch.no_grad()
    def obj(theta):
        w = torch.as_tensor(theta[:nf], device=DEVICE, dtype=torch.float64)
        b = float(theta[nf])
        s = X_oof @ w + b
        if sym_loss:
            seg_term = F.binary_cross_entropy_with_logits(s, y_clip)
        else:
            s_n = s[norm_mask]
            seg_term = F.binary_cross_entropy_with_logits(s_n, torch.zeros_like(s_n))
        bc = (tau * s[idx]).masked_fill(~mask, -torch.inf)
        lse = bc.logsumexp(1)
        bag = (lse - logL) / tau
        bl = F.binary_cross_entropy_with_logits(bag, yv_t)
        val = eta * seg_term + (1.0 - eta) * bl + 0.5 * lam * w.dot(w)
        ds = torch.zeros_like(s)
        if sym_loss:
            ds = (eta / n_all) * (s.sigmoid() - y_clip)
        else:
            ds[norm_mask] = (eta / n_norm) * s[norm_mask].sigmoid()
        wt = (bc - lse[:, None]).exp()
        bg = (1.0 - eta) * (bag.sigmoid() - yv_t) / len(yv_t)
        ds[flat_idx] += (bg[:, None] * wt)[mask]
        grad = torch.cat((X_oof.T @ ds + lam * w, ds.sum().view(1)))
        return float(val), grad.cpu().numpy()

    if mode == "convex_opt":
        bounds = [(0.0, 5.0), (0.0, 5.0), (-10.0, 10.0)]
        init = [1.0, 0.5, -1.5]
    elif mode in ("no_relmot", "no_consensus"):
        bounds = [(0.2, 5.0), (0.0, 5.0), (0.0, 3.0), (-10.0, 10.0)]
        init = [1.0, 0.5, 0.25, -1.5]
    else:
        bounds = [(0.2, 5.0), (0.0, 5.0), (0.0, 3.0), (0.0, 3.0), (-10.0, 10.0)]
        init = [1.0, 0.5, 0.25, 0.25, -1.5]

    res = minimize(obj, np.array(init, dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 600, "ftol": 0.0, "gtol": 1e-8})
    w_opt = torch.from_numpy(res.x[:nf].copy()).to(DEVICE)
    b_opt = float(res.x[nf])
    return (lambda ss, sm: make_one(ss, sm) @ w_opt + b_opt), {"w": res.x[:nf].tolist(), "b": b_opt, "success": bool(res.success)}


def run_attribution(s4, rd, finish, output, lock, split, key):
    from control_metrics import compute_boundary_zone_auc, paired_within_bootstrap

    global DEVICE
    DEVICE = s4.DEVICE
    bb, ds = key.split("__")
    reenc = ds == "sh_reencoded"
    if reenc:
        ds = "sh"
    core_cells = [(bb, ds, reenc)]
    results = {}
    for bb, ds, reenc in core_cells:
        t0 = time.time()
        tag = f"{bb}__{ds}{'_reencoded' if reenc else ''}"
        layer = int(lock["selected_layers"][tag])
        banks = s4.load_banks(bb)
        layers = rd.COMMON[bb]
        l_idx = layers.index(layer)
        bG = F.normalize(banks["G"][l_idx], dim=-1)
        bD = F.normalize(banks["D"][l_idx], dim=-1)

        tr = finish.load_train_subset_layers(bb, ds, [layer], reenc=reenc)
        te = finish.load_test_subset_layers(bb, ds, [layer], reenc=reenc)
        if ds == "sh":
            allowed = set(split["content_disjoint_test_ids"])
            include = [i for i, vid in enumerate(te["ids"]) if vid in allowed]
            if len(include) != len(allowed):
                raise ValueError("SH attribution does not cover the frozen content holdout")
            for field in ("ids", "rows", "mllm", "vmae", "masks", "spans", "groups"):
                te[field] = [te[field][i] for i in include]
        l_idx = 0
        D_sem = tr["mllm"][0].shape[-1]
        y_tr = tr["y"]
        lens_tr = [len(x) for x in tr["mllm"]]

        # Train whitening + Bank G / Bank D stats
        tr_sem_raw = [torch.from_numpy(x[:, l_idx, :]).to(DEVICE, dtype=torch.float64) for x in tr["mllm"]]
        tr_mot_raw = [torch.from_numpy(x).to(DEVICE, dtype=torch.float64) for x in tr["vmae"]]
        all_s = torch.cat(tr_sem_raw, 0)
        mu_s, sd_s = all_s.mean(0), all_s.var(0, unbiased=False).clamp_min(1e-8).sqrt()
        del all_s
        all_m = torch.cat(tr_mot_raw, 0)
        mu_m, sd_m = all_m.mean(0), all_m.var(0, unbiased=False).clamp_min(1e-8).sqrt()
        del all_m

        Zs_tr, Zm_tr, rG_tr, rD_tr = [], [], [], []
        for xs, xm in zip(tr_sem_raw, tr_mot_raw):
            u_ln = F.normalize(F.layer_norm(xs, (D_sem,), eps=1e-5), dim=-1, eps=1e-6)
            rG_tr.append(u_ln @ bG.T)
            rD_tr.append(u_ln @ bD)
            Zs_tr.append(((xs - mu_s) / sd_s).clamp(-10.0, 10.0))
            Zm_tr.append(((xm - mu_m) / sd_m).clamp(-10.0, 10.0))
        del tr_sem_raw, tr_mot_raw

        norm_g = torch.cat([g for g, yv in zip(rG_tr, y_tr) if yv == 0], dim=0)
        g_loc = norm_g.mean(0); g_c = norm_g - g_loc
        cov = g_c.T @ g_c / max(1, len(norm_g) - 1)
        cov = 0.80 * cov + (0.20 * cov.diagonal().mean().clamp_min(1e-8) + 1e-8) * torch.eye(6, device=DEVICE, dtype=torch.float64)
        eig, vecs = torch.linalg.eigh(cov)
        W_g = (vecs * eig.clamp_min(1e-8).rsqrt()) @ vecs.T
        gp_tr = [0.5 * (torch.logsumexp(2.0 * ((g - g_loc) @ W_g), dim=-1) - math.log(6.0)) for g in rG_tr]
        gp_all = torch.cat(gp_tr, 0)
        gp_mu, gp_sd = gp_all.mean(), gp_all.std(unbiased=False).clamp_min(1e-6)
        rd_all = torch.cat(rD_tr, 0)
        d_mu, d_sd = rd_all.mean(), rd_all.std(unbiased=False).clamp_min(1e-6)

        # Build propagated train features under 4 kernels: MS-FTAP, Sem-only, Mot-only, Gaussian-only
        Us_ms, Um, Us_sem, Us_motk, Us_gauss = [], [], [], [], []
        tg_ms, td_ms = [], []
        for zs, zm, gp, rd_v in zip(Zs_tr, Zm_tr, gp_tr, rD_tr):
            wms = s4.ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
            wsem = s4.ms_bilateral_affinity(zs, None, 3.0, 0.45, causal=False)
            wmot_k = s4.ms_bilateral_affinity(zm, None, 3.0, 0.55, causal=False)
            wgauss = s4.ms_bilateral_affinity(torch.zeros_like(zs[:, :2]), None, 3.0, 1e6, causal=False)
            wm = s4.ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)
            Us_ms.append(F.normalize(wms @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem))
            Us_sem.append(F.normalize(wsem @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem))
            Us_motk.append(F.normalize(wmot_k @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem))
            Us_gauss.append(F.normalize(wgauss @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem))
            Um.append(F.normalize(wm @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0))
            tg_ms.append(wms @ ((gp - gp_mu) / gp_sd))
            td_ms.append(wms @ ((rd_v - d_mu) / d_sd))
        del Zs_tr, Zm_tr, rG_tr, rD_tr, gp_tr
        torch.cuda.empty_cache()

        # Fit M1 semantic head (Asym-MIL) + Motion head (Asym-MIL) + Pure Sym-MIL dual heads
        ws_ms, bs_ms, _ = s4.fit_asym_mil_fp64(torch.cat(Us_ms, 0), lens_tr, y_tr)
        s_m1_raw_tr = [u @ ws_ms + bs_ms for u in Us_ms]
        q95_m1 = float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(s_m1_raw_tr, y_tr) if yv == 0]), 0.95).item())
        s_m1_tr = [s4.apply_asym_gate_one(s, tg, q95_m1) for s, tg in zip(s_m1_raw_tr, tg_ms)]

        wm, bm, _ = s4.fit_asym_mil_fp64(torch.cat(Um, 0), lens_tr, y_tr)
        s_mot_tr = [u @ wm + bm for u in Um]

        # Pure Loss-Only Toggle: Dual_SymMIL (exact same MS-FTAP, Bank G, AsymGate, OOF-CRG structure, ONLY Sym-MIL loss!)
        ws_sym, bs_sym, _ = fit_sym_mil_fp64_wrapper(torch.cat(Us_ms, 0), lens_tr, y_tr)
        s_sym_raw_tr = [u @ ws_sym + bs_sym for u in Us_ms]
        q95_sym = float(torch.quantile(torch.cat([s.sigmoid() for s, yv in zip(s_sym_raw_tr, y_tr) if yv == 0]), 0.95).item())
        wm_sym, bm_sym, _ = fit_sym_mil_fp64_wrapper(torch.cat(Um, 0), lens_tr, y_tr)

        # Kernel ablation heads (all Asym-MIL on identical frozen streams, changing only W!)
        ws_k_sem, bs_k_sem, _ = s4.fit_asym_mil_fp64(torch.cat(Us_sem, 0), lens_tr, y_tr)
        ws_k_mot, bs_k_mot, _ = s4.fit_asym_mil_fp64(torch.cat(Us_motk, 0), lens_tr, y_tr)
        ws_k_gau, bs_k_gau, _ = s4.fit_asym_mil_fp64(torch.cat(Us_gauss, 0), lens_tr, y_tr)

        # Inner 4-fold OOF for Asym & Sym + Independent Outer Calibration Fold check
        in_folds = s4.build_inner_group_folds(tr["rows"], n_splits=4)
        N_tr = len(y_tr)
        oof_m1, oof_mot = [None] * N_tr, [None] * N_tr
        oof_sym_s, oof_sym_m = [None] * N_tr, [None] * N_tr
        for itr, iva in in_folds:
            yi, li = y_tr[itr], [lens_tr[i] for i in itr]
            wsi, bsi, _ = s4.fit_asym_mil_fp64(torch.cat([Us_ms[i] for i in itr], 0), li, yi, maxiter=500)
            qsi = float(torch.quantile(torch.cat([(Us_ms[i] @ wsi + bsi).sigmoid() for i in itr if y_tr[i] == 0]), 0.95).item())
            wmi, bmi, _ = s4.fit_asym_mil_fp64(torch.cat([Um[i] for i in itr], 0), li, yi, maxiter=500)

            wsi_sym, bsi_sym, _ = fit_sym_mil_fp64_wrapper(torch.cat([Us_ms[i] for i in itr], 0), li, yi)
            qsi_sym = float(torch.quantile(torch.cat([(Us_ms[i] @ wsi_sym + bsi_sym).sigmoid() for i in itr if y_tr[i] == 0]), 0.95).item())
            wmi_sym, bmi_sym, _ = fit_sym_mil_fp64_wrapper(torch.cat([Um[i] for i in itr], 0), li, yi)

            for i in iva:
                oof_m1[i] = s4.apply_asym_gate_one(Us_ms[i] @ wsi + bsi, tg_ms[i], qsi)
                oof_mot[i] = Um[i] @ wmi + bmi
                oof_sym_s[i] = s4.apply_asym_gate_one(Us_ms[i] @ wsi_sym + bsi_sym, tg_ms[i], qsi_sym)
                oof_sym_m[i] = Um[i] @ wmi_sym + bmi_sym

        # Fit fair fusion variants on identical OOF streams + InSample CRG
        f_avg, p_avg = fit_oof_crg_custom(oof_m1, oof_mot, y_tr, mode="simple_avg")
        f_cvx, p_cvx = fit_oof_crg_custom(oof_m1, oof_mot, y_tr, mode="convex_opt")
        f_nrm, p_nrm = fit_oof_crg_custom(oof_m1, oof_mot, y_tr, mode="no_relmot")
        f_nco, p_nco = fit_oof_crg_custom(oof_m1, oof_mot, y_tr, mode="no_consensus")
        f_ful, p_ful = s4.fit_oof_crg(oof_m1, oof_mot, y_tr)
        f_ins, p_ins = s4.fit_oof_crg(s_m1_tr, s_mot_tr, y_tr)  # In-sample (no OOF!)
        f_dual_sym, p_dual_sym = fit_oof_crg_custom(oof_sym_s, oof_sym_m, y_tr, mode="full", sym_loss=True)

        tau99_oof_full = float(torch.quantile(torch.cat([s4.smooth_1d(f_ful(oof_m1[i], oof_mot[i]).sigmoid()) for i in range(N_tr) if y_tr[i] == 0]), 0.99).item())
        tau99_insample = float(torch.quantile(torch.cat([s4.smooth_1d(f_ins(s_m1_tr[i], s_mot_tr[i]).sigmoid()) for i in range(N_tr) if y_tr[i] == 0]), 0.99).item())

        # Factorial Gate tau99s (Bank D/G x OldGate/AsymGate on identical s_m1_raw_tr)
        def old_gate(s, tg):
            return s + 1.5 * s.sigmoid() * tg
        gate_taus = {
            "NoGate": float(torch.quantile(torch.cat([s4.smooth_1d(s.sigmoid()) for s, yv in zip(s_m1_raw_tr, y_tr) if yv == 0]), 0.99).item()),
            "BankD_OldGate": float(torch.quantile(torch.cat([s4.smooth_1d(old_gate(s, td).sigmoid()) for s, td, yv in zip(s_m1_raw_tr, td_ms, y_tr) if yv == 0]), 0.99).item()),
            "BankD_AsymGate": float(torch.quantile(torch.cat([s4.smooth_1d(s4.apply_asym_gate_one(s, td, q95_m1).sigmoid()) for s, td, yv in zip(s_m1_raw_tr, td_ms, y_tr) if yv == 0]), 0.99).item()),
            "BankG_OldGate": float(torch.quantile(torch.cat([s4.smooth_1d(old_gate(s, tg).sigmoid()) for s, tg, yv in zip(s_m1_raw_tr, tg_ms, y_tr) if yv == 0]), 0.99).item()),
            "BankG_AsymGate": float(torch.quantile(torch.cat([s4.smooth_1d(s4.apply_asym_gate_one(s, tg, q95_m1).sigmoid()) for s, tg, yv in zip(s_m1_raw_tr, tg_ms, y_tr) if yv == 0]), 0.99).item()),
        }

        del Us_ms, Um, Us_sem, Us_motk, Us_gauss, tg_ms, td_ms, oof_m1, oof_mot, oof_sym_s, oof_sym_m
        torch.cuda.empty_cache()

        # Stream official test set 1 video at a time for ALL attribution arms!
        arm_names = [
            "SimpleAvg", "ConvexOpt", "CRG_InSample", "CRG_NoRelMot", "CRG_NoConsensus", "CRG_Full",
            "Dual_SymMIL",
            "K_Gaussian", "K_SemOnly", "K_MotOnly", "K_MSFTAP",
            "Gate_NoGate", "Gate_BankD_Old", "Gate_BankD_Asym", "Gate_BankG_Old", "Gate_BankG_Asym",
        ]
        preds: Dict[str, List[np.ndarray]] = {k: [] for k in arm_names}

        with torch.no_grad():
            for x_np, m_np in zip(te["mllm"], te["vmae"]):
                xs = torch.from_numpy(x_np[:, l_idx, :]).to(DEVICE, dtype=torch.float64)
                xm = torch.from_numpy(m_np).to(DEVICE, dtype=torch.float64)
                zs = ((xs - mu_s) / sd_s).clamp(-10.0, 10.0)
                zm = ((xm - mu_m) / sd_m).clamp(-10.0, 10.0)
                u_ln = F.normalize(F.layer_norm(xs, (D_sem,), eps=1e-5), dim=-1, eps=1e-6)
                rg = u_ln @ bG.T
                gp = 0.5 * (torch.logsumexp(2.0 * ((rg - g_loc) @ W_g), dim=-1) - math.log(6.0))
                gz = (gp - gp_mu) / gp_sd
                dz = ((u_ln @ bD) - d_mu) / d_sd

                wms = s4.ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=False)
                wsem = s4.ms_bilateral_affinity(zs, None, 3.0, 0.45, causal=False)
                wmot_k = s4.ms_bilateral_affinity(zm, None, 3.0, 0.55, causal=False)
                wgauss = s4.ms_bilateral_affinity(torch.zeros_like(zs[:, :2]), None, 3.0, 1e6, causal=False)
                wm_a = s4.ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=False)

                us_ms = F.normalize(wms @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
                us_sem = F.normalize(wsem @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
                us_motk = F.normalize(wmot_k @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
                us_gau = F.normalize(wgauss @ zs, dim=-1, eps=1e-6) * math.sqrt(D_sem)
                um_v = F.normalize(wm_a @ zm, dim=-1, eps=1e-6) * math.sqrt(768.0)

                tg_v = wms @ gz
                td_v = wms @ dz

                s_m1_raw = us_ms @ ws_ms + bs_ms
                s_m1 = s4.apply_asym_gate_one(s_m1_raw, tg_v, q95_m1)
                s_mot = um_v @ wm + bm

                s_sym = s4.apply_asym_gate_one(us_ms @ ws_sym + bs_sym, tg_v, q95_sym)
                s_sym_m = um_v @ wm_sym + bm_sym

                # Fair fusion arms
                preds["SimpleAvg"].append(s4.smooth_1d(f_avg(s_m1, s_mot).sigmoid()).cpu().numpy())
                preds["ConvexOpt"].append(s4.smooth_1d(f_cvx(s_m1, s_mot).sigmoid()).cpu().numpy())
                preds["CRG_InSample"].append(s4.smooth_1d(f_ins(s_m1, s_mot).sigmoid()).cpu().numpy())
                preds["CRG_NoRelMot"].append(s4.smooth_1d(f_nrm(s_m1, s_mot).sigmoid()).cpu().numpy())
                preds["CRG_NoConsensus"].append(s4.smooth_1d(f_nco(s_m1, s_mot).sigmoid()).cpu().numpy())
                preds["CRG_Full"].append(s4.smooth_1d(f_ful(s_m1, s_mot).sigmoid()).cpu().numpy())
                preds["Dual_SymMIL"].append(s4.smooth_1d(f_dual_sym(s_sym, s_sym_m).sigmoid()).cpu().numpy())

                # Kernel ablation arms (pure semantic head, no gate, isolating W!)
                preds["K_Gaussian"].append(s4.smooth_1d((us_gau @ ws_k_gau + bs_k_gau).sigmoid()).cpu().numpy())
                preds["K_SemOnly"].append(s4.smooth_1d((us_sem @ ws_k_sem + bs_k_sem).sigmoid()).cpu().numpy())
                preds["K_MotOnly"].append(s4.smooth_1d((us_motk @ ws_k_mot + bs_k_mot).sigmoid()).cpu().numpy())
                preds["K_MSFTAP"].append(s4.smooth_1d(s_m1_raw.sigmoid()).cpu().numpy())

                # Gate factorial arms
                preds["Gate_NoGate"].append(s4.smooth_1d(s_m1_raw.sigmoid()).cpu().numpy())
                preds["Gate_BankD_Old"].append(s4.smooth_1d(old_gate(s_m1_raw, td_v).sigmoid()).cpu().numpy())
                preds["Gate_BankD_Asym"].append(s4.smooth_1d(s4.apply_asym_gate_one(s_m1_raw, td_v, q95_m1).sigmoid()).cpu().numpy())
                preds["Gate_BankG_Old"].append(s4.smooth_1d(old_gate(s_m1_raw, tg_v).sigmoid()).cpu().numpy())
                preds["Gate_BankG_Asym"].append(s4.smooth_1d(s_m1.sigmoid()).cpu().numpy())

        arm_metrics = {}
        for k in arm_names:
            t_use = None
            if k == "CRG_Full":
                t_use = tau99_oof_full
            elif k == "CRG_InSample":
                t_use = tau99_insample
            elif k.startswith("Gate_"):
                gmap = {
                    "Gate_NoGate": "NoGate",
                    "Gate_BankD_Old": "BankD_OldGate",
                    "Gate_BankD_Asym": "BankD_AsymGate",
                    "Gate_BankG_Old": "BankG_OldGate",
                    "Gate_BankG_Asym": "BankG_AsymGate",
                }
                t_use = gate_taus[gmap[k]]
            m = s4.eval_official_metrics(preds[k], te["masks"], te["spans"], tau99=t_use)
            if k.startswith("K_"):
                m["boundary_auc_r3"] = compute_boundary_zone_auc(preds[k], te["masks"], te["spans"], radius_clips=3)
            arm_metrics[k] = m

        # Paired bootstraps for key attribution hypotheses
        pm = "ap" if ds in ("xd", "sh") else "auc"
        pair_boot = {
            "CRG_Full_vs_SimpleAvg_primary": s4.paired_group_bootstrap(preds["CRG_Full"], preds["SimpleAvg"], te["masks"], te["spans"], te["groups"], metric=pm),
            "CRG_Full_vs_SimpleAvg_within": paired_within_bootstrap(preds["CRG_Full"], preds["SimpleAvg"], te["masks"], te["spans"], te["groups"]),
            "CRG_Full_vs_ConvexOpt_primary": s4.paired_group_bootstrap(preds["CRG_Full"], preds["ConvexOpt"], te["masks"], te["spans"], te["groups"], metric=pm),
            "CRG_Full_vs_ConvexOpt_within": paired_within_bootstrap(preds["CRG_Full"], preds["ConvexOpt"], te["masks"], te["spans"], te["groups"]),
            "CRG_Full_vs_DualSymMIL_auc": s4.paired_group_bootstrap(preds["CRG_Full"], preds["Dual_SymMIL"], te["masks"], te["spans"], te["groups"], metric="auc"),
            "CRG_Full_vs_DualSymMIL_ap": s4.paired_group_bootstrap(preds["CRG_Full"], preds["Dual_SymMIL"], te["masks"], te["spans"], te["groups"], metric="ap"),
            "CRG_Full_vs_DualSymMIL_within": paired_within_bootstrap(preds["CRG_Full"], preds["Dual_SymMIL"], te["masks"], te["spans"], te["groups"]),
            "K_MSFTAP_vs_SemOnly_within": paired_within_bootstrap(preds["K_MSFTAP"], preds["K_SemOnly"], te["masks"], te["spans"], te["groups"]),
        }

        results[tag] = {
            "layer": layer,
            "seconds": round(time.time() - t0, 1),
            "metrics": arm_metrics,
            "paired_bootstrap": pair_boot,
        }
        print(
            f"  [{tag:24s}] Avg={arm_metrics['SimpleAvg']['pooled_ap' if ds!='ucf' else 'pooled_auc']:5.2f} "
            f"Cvx={arm_metrics['ConvexOpt']['pooled_ap' if ds!='ucf' else 'pooled_auc']:5.2f} "
            f"InS={arm_metrics['CRG_InSample']['pooled_ap' if ds!='ucf' else 'pooled_auc']:5.2f} "
            f"Full={arm_metrics['CRG_Full']['pooled_ap' if ds!='ucf' else 'pooled_auc']:5.2f} | "
            f"DualSym->Asym W: {arm_metrics['Dual_SymMIL']['video_within']:5.2f}->{arm_metrics['CRG_Full']['video_within']:5.2f} "
            f"({pair_boot['CRG_Full_vs_DualSymMIL_within']['delta']:+5.2f}) | "
            f"[{time.time()-t0:.1f}s]",
            flush=True,
        )
        directory = output / "attribution"
        directory.mkdir(exist_ok=True)
        if any(len(values) != len(te["ids"]) for values in preds.values()):
            raise ValueError(f"Attribution scores and video IDs disagree for {key}")
        write_npz(directory / f"{key}_scores.npz", ids=np.array(te["ids"]),
                  clip_counts=np.array([len(x) for x in te["spans"]], dtype=np.int32),
                  **{arm: np.concatenate(values).astype(np.float64) for arm, values in preds.items()})
        del tr, te, preds
        gc.collect()
        torch.cuda.empty_cache()

    (output / "attribution").mkdir(exist_ok=True)
    write_json(output / "attribution" / f"{key}.json", results[key])
