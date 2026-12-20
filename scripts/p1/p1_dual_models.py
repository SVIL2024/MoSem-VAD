#!/usr/bin/env python3
"""Shared Matched Dual-Stream High-Capacity Asym-MIL Neural Baselines (P1-1 & P1-2).

Implements two high-capacity neural baselines trained on the EXACT same frozen dual-stream
features (whitened MLLM l* + whitened VideoMAEv2-Base), exact same Asymmetric Normal-Only
Hybrid MIL objective (tau=2.0, eta=0.25), and exact same k9 (sigma=0.4) post-smoothing
as MoSem-VAD:
  1. DualMLPAsymMIL    : ~2.30M-2.57M params/seed (6.91M-7.70M 3-seed ensemble)
  2. DualConv1DAsymMIL : ~0.71M-0.78M params/seed (2.14M-2.34M 3-seed ensemble),
                         3 residual dilated temporal Conv1D blocks (k=3, d=1,2,4).
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mosem_vad.ms_asymlasp import causal_denoise_1d


class DualMLPAsymMIL(nn.Module):
    """Clip-wise dual-stream MLP with per-modality LayerNorm."""

    def __init__(self, d_sem: int, d_mot: int = 768) -> None:
        super().__init__()
        self.ln_s = nn.LayerNorm(d_sem)
        self.ln_m = nn.LayerNorm(d_mot)
        self.net = nn.Sequential(
            nn.Linear(d_sem + d_mot, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )

    def forward(self, zs: torch.Tensor, zm: torch.Tensor) -> torch.Tensor:
        # zs: [..., d_sem], zm: [..., d_mot] -> [...]
        x = torch.cat([self.ln_s(zs), self.ln_m(zm)], dim=-1)
        return self.net(x).squeeze(-1)


class _ResDilatedConvBlock(nn.Module):
    """Mathematically exact kernel_size=3 dilated 1D convolution via 3-tap shifted GEMM.

    Identical math, receptive field, parameter count (3*C*C + C), and Kaiming init fan_in=3*C
    as nn.Conv1d(C, C, kernel_size=3, padding=dilation, dilation=dilation), while remaining
    100% deterministic and avoiding cuDNN's 15x-slower deterministic dilated conv1d backward.
    """

    def __init__(self, channels: int, dilation: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.dilation = int(dilation)
        self.conv_proj = nn.Linear(3 * channels, channels)
        self.ln = nn.LayerNorm(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, C], mask: [B, T] bool
        if mask is not None:
            x_in = x * mask.unsqueeze(-1).to(x.dtype)
        else:
            x_in = x
        t_len = x_in.shape[1]
        d = self.dilation
        xp = F.pad(x_in, (0, 0, d, d))  # [B, T + 2d, C]
        cat3 = torch.cat((xp[:, :t_len], xp[:, d : d + t_len], xp[:, 2 * d : 2 * d + t_len]), dim=-1)
        h = self.conv_proj(cat3)
        h = self.drop(self.act(self.ln(h)))
        out = x + h
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out


class DualConv1DAsymMIL(nn.Module):
    """Multi-scale residual dilated Conv1D temporal head over dual-stream features."""

    def __init__(self, d_sem: int, d_mot: int = 768, hidden: int = 128) -> None:
        super().__init__()
        self.ln_s = nn.LayerNorm(d_sem)
        self.ln_m = nn.LayerNorm(d_mot)
        self.proj = nn.Sequential(
            nn.Linear(d_sem + d_mot, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.blocks = nn.ModuleList([
            _ResDilatedConvBlock(hidden, dilation=1, dropout=0.20),
            _ResDilatedConvBlock(hidden, dilation=2, dropout=0.20),
            _ResDilatedConvBlock(hidden, dilation=4, dropout=0.20),
        ])
        self.head = nn.Linear(hidden, 1)

    def forward(
        self,
        zs: torch.Tensor,
        zm: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # zs: [B, T, d_sem], zm: [B, T, d_mot] -> [B, T]
        x = torch.cat([self.ln_s(zs), self.ln_m(zm)], dim=-1)
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h, mask=mask)
        return self.head(h).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _pack_padded_batch(
    zs_list: Sequence[torch.Tensor],
    zm_list: Sequence[torch.Tensor],
    idxs: Sequence[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(idxs)
    lens = [int(zs_list[i].shape[0]) for i in idxs]
    t_max = max(lens)
    d_s = zs_list[idxs[0]].shape[-1]
    d_m = zm_list[idxs[0]].shape[-1]
    zs_pad = torch.zeros((bsz, t_max, d_s), device=device, dtype=torch.float32)
    zm_pad = torch.zeros((bsz, t_max, d_m), device=device, dtype=torch.float32)
    mask = torch.zeros((bsz, t_max), device=device, dtype=torch.bool)
    for b, i in enumerate(idxs):
        L = lens[b]
        zs_pad[b, :L] = zs_list[i].to(device=device, dtype=torch.float32)
        zm_pad[b, :L] = zm_list[i].to(device=device, dtype=torch.float32)
        mask[b, :L] = True
    log_l = torch.tensor([math.log(L) for L in lens], device=device, dtype=torch.float32)
    return zs_pad, zm_pad, mask, log_l


def train_dual_asym_mil_model(
    arch: str,
    zs_list: Sequence[torch.Tensor],
    zm_list: Sequence[torch.Tensor],
    y_vids: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 30,
    batch_bags: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    eta: float = 0.25,
    tau: float = 2.0,
    device: torch.device | str = "cuda",
) -> nn.Module:
    """Train DualMLPAsymMIL or DualConv1DAsymMIL with exact Asym-MIL video-bag loss."""
    dev = torch.device(device)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    d_s = int(zs_list[0].shape[-1])
    d_m = int(zm_list[0].shape[-1])
    if arch == "mlp":
        model: nn.Module = DualMLPAsymMIL(d_s, d_m).to(dev)
    elif arch == "conv1d":
        model = DualConv1DAsymMIL(d_s, d_m).to(dev)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    # Pre-pack all bags once into contiguous GPU tensors (40x faster, bit-for-bit identical!)
    lens_all = [int(z.shape[0]) for z in zs_list]
    t_global = max(lens_all)
    n_total = len(lens_all)
    zs_all = torch.zeros((n_total, t_global, d_s), device=dev, dtype=torch.float32)
    zm_all = torch.zeros((n_total, t_global, d_m), device=dev, dtype=torch.float32)
    mask_all = torch.zeros((n_total, t_global), device=dev, dtype=torch.bool)
    for i in range(n_total):
        L = lens_all[i]
        zs_all[i, :L] = zs_list[i].to(device=dev, dtype=torch.float32)
        zm_all[i, :L] = zm_list[i].to(device=dev, dtype=torch.float32)
        mask_all[i, :L] = True
    lens_arr = np.asarray(lens_all, dtype=np.int64)
    log_l_all = torch.tensor([math.log(L) for L in lens_all], device=dev, dtype=torch.float32)

    y_arr = np.asarray(y_vids, dtype=np.int64)
    y_dev = torch.as_tensor(y_arr, device=dev, dtype=torch.float32)
    norm_ids = np.flatnonzero(y_arr == 0)
    abn_ids = np.flatnonzero(y_arr == 1)
    n_steps = max(1, math.ceil(n_total / float(batch_bags)))
    # Ensure every step gets at least 1 normal video
    n_steps = min(n_steps, max(1, len(norm_ids)))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        perm_n = rng.permutation(norm_ids)
        perm_a = rng.permutation(abn_ids)
        chunks_n = np.array_split(perm_n, n_steps)
        chunks_a = np.array_split(perm_a, n_steps)
        step_order = rng.permutation(n_steps)

        for si in step_order:
            b_ids_np = np.concatenate([chunks_n[si], chunks_a[si]])
            if b_ids_np.size == 0:
                continue
            t_max = int(lens_arr[b_ids_np].max())
            b_idx = torch.as_tensor(b_ids_np, device=dev, dtype=torch.long)
            zs_pad = zs_all.index_select(0, b_idx)[:, :t_max]
            zm_pad = zm_all.index_select(0, b_idx)[:, :t_max]
            mask = mask_all.index_select(0, b_idx)[:, :t_max]
            log_l = log_l_all.index_select(0, b_idx)
            yb = y_dev.index_select(0, b_idx)

            opt.zero_grad(set_to_none=True)
            if arch == "mlp":
                logits = model(zs_pad, zm_pad)  # [B, T]
            else:
                logits = model(zs_pad, zm_pad, mask=mask)  # [B, T]

            # Bag-level LSE MIL loss (exact tau=2.0 normalized log-sum-exp)
            scaled = (tau * logits).masked_fill(~mask, -1e9)
            lse = torch.logsumexp(scaled, dim=1)
            bag_logit = (lse - log_l) / tau
            loss_bag = F.binary_cross_entropy_with_logits(bag_logit, yb)

            # Normal-only dense clip loss
            norm_clip_mask = mask & (yb[:, None] < 0.5)
            s_norm = logits[norm_clip_mask]
            loss_norm = F.binary_cross_entropy_with_logits(s_norm, torch.zeros_like(s_norm))

            loss = (1.0 - eta) * loss_bag + eta * loss_norm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def predict_dual_model_probs(
    model: nn.Module,
    arch: str,
    zs_list: Sequence[torch.Tensor],
    zm_list: Sequence[torch.Tensor],
    device: torch.device | str = "cuda",
    denoise: bool = True,
) -> List[np.ndarray]:
    """Predict per-video float64 clip probabilities (with k9 sigma=0.4 smoothing)."""
    dev = torch.device(device)
    model.eval()
    out: List[np.ndarray] = []
    for zs, zm in zip(zs_list, zm_list):
        zsf = zs.to(device=dev, dtype=torch.float32)
        zmf = zm.to(device=dev, dtype=torch.float32)
        if arch == "mlp":
            logits = model(zsf, zmf).double()
        else:
            logits = model(zsf.unsqueeze(0), zmf.unsqueeze(0), mask=None).squeeze(0).double()
        probs = logits.sigmoid()
        if denoise:
            probs = causal_denoise_1d(probs, causal=False)
        out.append(probs.cpu().numpy().astype(np.float64))
    return out


def fit_predict_dual_highcap_with_oof(
    arch: str,
    zs_tr: Sequence[torch.Tensor],
    zm_tr: Sequence[torch.Tensor],
    y_tr: np.ndarray,
    in_folds: Sequence[Tuple[Sequence[int], Sequence[int]]],
    zs_te: Sequence[torch.Tensor],
    zm_te: Sequence[torch.Tensor],
    *,
    seeds: Sequence[int] = (42, 234, 2026),
    epochs: int = 30,
    batch_bags: int = 32,
    device: torch.device | str = "cuda",
) -> Dict[str, object]:
    """Train 3-seed ensemble + matched 3-seed 4-fold inner-OOF tau99 (plus seed-0 reference)."""
    per_seed_preds: Dict[int, List[np.ndarray]] = {}
    param_count = None
    for s in seeds:
        net = train_dual_asym_mil_model(
            arch, zs_tr, zm_tr, y_tr,
            seed=s, epochs=epochs, batch_bags=batch_bags, device=device,
        )
        if param_count is None:
            param_count = count_parameters(net)
        per_seed_preds[int(s)] = predict_dual_model_probs(net, arch, zs_te, zm_te, device=device, denoise=True)
        del net

    ens_preds = [
        np.mean([per_seed_preds[int(s)][i] for s in seeds], axis=0).astype(np.float64)
        for i in range(len(zs_te))
    ]

    # Train-only 4-fold inner OOF for leak-free tau99 operating point:
    # Average the EXACT SAME 3-seed ensemble per fold so OOF calibration matches test ens_preds!
    oof_norm_probs_ens: List[np.ndarray] = []
    oof_norm_probs_s0: List[np.ndarray] = []
    for itr, iva in in_folds:
        va_norm = [i for i in iva if int(y_tr[i]) == 0]
        if not va_norm:
            continue
        fold_seed_preds: List[List[np.ndarray]] = []
        for s in seeds:
            net_f = train_dual_asym_mil_model(
                arch,
                [zs_tr[i] for i in itr],
                [zm_tr[i] for i in itr],
                y_tr[itr],
                seed=int(s),
                epochs=epochs,
                batch_bags=batch_bags,
                device=device,
            )
            fold_seed_preds.append(
                predict_dual_model_probs(
                    net_f, arch,
                    [zs_tr[i] for i in va_norm],
                    [zm_tr[i] for i in va_norm],
                    device=device, denoise=True,
                )
            )
            del net_f
        oof_norm_probs_s0.extend(fold_seed_preds[0])
        for v_idx in range(len(va_norm)):
            oof_norm_probs_ens.append(
                np.mean([fold_seed_preds[si][v_idx] for si in range(len(seeds))], axis=0).astype(np.float64)
            )
    tau99_oof = float(np.quantile(np.concatenate(oof_norm_probs_ens), 0.99)) if oof_norm_probs_ens else float("nan")
    tau99_oof_seed0 = float(np.quantile(np.concatenate(oof_norm_probs_s0), 0.99)) if oof_norm_probs_s0 else float("nan")
    return {
        "arch": arch,
        "params_per_seed": int(param_count or 0),
        "params_ensemble": int((param_count or 0) * len(seeds)),
        "seeds": [int(s) for s in seeds],
        "tau99_oof": tau99_oof,
        "tau99_oof_seed0": tau99_oof_seed0,
        "per_seed_preds": per_seed_preds,
        "ens_preds": ens_preds,
    }
