"""CPU tests for MS-AsymLASP training, checkpoints and inference."""
import math
import numpy as np
import pytest
import torch


def test_raw_video_semantic_and_motion_clip_sampling(tmp_path):
    from PIL import Image
    from scripts.extract_features import decode_video_segments
    from scripts.extract_videomaev2 import selected_frames_16

    for frame in range(27):
        Image.fromarray(np.full((3, 4, 3), frame, dtype=np.uint8)).save(tmp_path / f"{frame:03}.png")
    n_frames, n_clips, indices, semantic = decode_video_segments(tmp_path)
    assert (n_frames, n_clips, indices) == (27, 2, [0, 1])
    for i, clip in enumerate(semantic):
        np.testing.assert_array_equal(clip[:, 0, 0, 0], selected_frames_16(i, n_frames, num_frames=8))
    assert selected_frames_16(1, n_frames) == [24, 25] + [26] * 14


def _make_synthetic_dataset(seed: int = 1234, n_vids: int = 24, n_layers: int = 4, dim: int = 32):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(dim,)).astype(np.float32)
    signal /= np.linalg.norm(signal)

    arrays, labels, lens = [], [], []
    for i in range(n_vids):
        t_len = int(rng.integers(10, 26))
        y = int(i % 2 == 1)
        x = rng.normal(scale=0.6, size=(t_len, n_layers, dim)).astype(np.float32)
        # Inject strong channel anisotropy + cone bias
        x += 5.0
        x[:, :, 0] *= 15.0
        if y == 1:
            # Sparse anomaly burst on 3 consecutive segments
            s0 = t_len // 3
            x[s0 : s0 + 3, :, :] += 2.2 * signal[None, None, :]
        arrays.append(x)
        labels.append(y)
        lens.append(t_len)
    return arrays, labels, lens, signal


def test_semantic_cache_reuse_respects_batch_and_input(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    from scripts import extract_features as cli

    video = tmp_path / "input.mp4"
    video.write_bytes(b"first version")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"id": "v", "video_path": str(video)}]))
    calls = []

    class Extractor:
        def __init__(self, **settings):
            self.layers = (24,)
            self.image_size = (224, 224)
            self.model_path = "fixture"
            self.spec = SimpleNamespace(name="internvl3")

        def extract_clips(self, clips, batch_size):
            calls.append(batch_size)
            return np.ones((1, 1, 2), dtype=np.float32) * batch_size

    monkeypatch.setattr(cli, "FrozenMLLMExtractor", Extractor)
    monkeypatch.setattr(cli, "decode_video_segments", lambda *a, **kw: (24, 1, [0], [None]))
    command = ["extract_features.py", "--manifest", str(manifest), "--out-dir", str(tmp_path),
               "--backbone", "internvl3-8b", "--flat-names", "--batch-size"]
    for size in (1, 1, 2):
        monkeypatch.setattr(sys, "argv", command + [str(size)])
        cli.main()
    video.write_bytes(b"second version")
    cli.main()
    assert calls == [1, 2, 2]


def test_causal_mask_excludes_extreme_future_logits_before_exponentiation():
    from mosem_vad.ms_asymlasp import _safe_masked_softmax, rel_motion_surge

    motion = torch.tensor([1., 2.], dtype=torch.float64)
    semantic = torch.tensor([1000., -1000.], dtype=torch.float64)
    actual = rel_motion_surge(motion, semantic, causal=True)
    torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0, rtol=0)
    torch.testing.assert_close(actual[:1], rel_motion_surge(motion[:1], semantic[:1], causal=True))
    with pytest.raises(ValueError, match="allowed key"):
        _safe_masked_softmax(semantic[None, :], torch.zeros((1, 2), dtype=torch.bool))


def test_s_simple_rejects_shallow_shortcut_layer():
    from mosem_vad.s_simple import compute_s_simple_scores

    rng = np.random.default_rng(2026)
    dim = 32
    sig = rng.normal(size=(dim,))
    sig /= np.linalg.norm(sig)

    videos, labels = [], []
    for i in range(20):
        t_len = 14
        y = int(i % 2 == 1)
        # Layer 0: pure static camera-ID shortcut (high between-video variance, tiny temporal variance)
        cam_vec = rng.normal(scale=6.0, size=(1, dim))
        l0 = cam_vec + rng.normal(scale=0.05, size=(t_len, dim))
        # Layer 1: deep semantic layer (temporal burst aligned with Bank D direction)
        l1 = rng.normal(scale=0.6, size=(t_len, dim))
        if y == 1:
            l1[5:9] += 3.0 * sig[None, :]
        videos.append(np.stack([l0, l1], axis=1).astype(np.float32))
        labels.append(y)

    bank_d = np.stack([sig, sig], axis=0)
    best_layer, scores = compute_s_simple_scores(videos, labels, bank_d, layer_ids=[3, 24])
    assert best_layer == 24
    assert scores[0].btwn_var_frac > 0.90
    assert scores[1].t_temp > scores[0].t_temp
    assert scores[1].s_simple > scores[0].s_simple


def test_ms_asymlasp_full_pipeline_and_causal_prefix_exactness():
    from mosem_vad.ms_asymlasp import (
        NormalWhitenedPriorGate,
        OOFCRGFusion,
        apply_ms_ftap,
        build_inner_group_folds,
        causal_denoise_1d,
        fit_asym_mil_fp64,
        rel_motion_surge,
    )

    rng = np.random.default_rng(77)
    d_s, d_m = 24, 12
    sig_s = rng.normal(size=(d_s,))
    sig_s /= np.linalg.norm(sig_s)
    sig_m = rng.normal(size=(d_m,))
    sig_m /= np.linalg.norm(sig_m)

    sem_list, mot_list, y_vid, lens, groups = [], [], [], [], []
    for i in range(24):
        t_len = int(rng.integers(10, 18))
        y = int(i % 2 == 1)
        xs = rng.normal(scale=0.5, size=(t_len, d_s))
        xm = rng.normal(scale=0.5, size=(t_len, d_m))
        if y == 1:
            xs[4:7] += 2.2 * sig_s
            xm[4:7] += 2.2 * sig_m
        sem_list.append(torch.from_numpy(xs))
        mot_list.append(torch.from_numpy(xm))
        y_vid.append(y)
        lens.append(t_len)
        groups.append(f"grp_{i // 2}")

    # 1. MS-FTAP offline & causal strict prefix invariance
    zs0, zm0 = sem_list[1], mot_list[1]
    hs_full, hm_full, wc_full = apply_ms_ftap(zs0, zm0, causal=True)
    assert torch.allclose(wc_full.sum(dim=-1), torch.ones(len(zs0), dtype=torch.float64), atol=1e-12)
    assert float(torch.triu(wc_full, diagonal=1).abs().max()) == 0.0
    for k in (1, 5, 9):
        hs_pre, hm_pre, _ = apply_ms_ftap(zs0[:k], zm0[:k], causal=True)
        assert torch.allclose(hs_pre, hs_full[:k], atol=1e-12)
        assert torch.allclose(hm_pre, hm_full[:k], atol=1e-12)

    # 2. Exact float64 Asym-MIL convergence + bit-exact repeatability
    hs_all = [apply_ms_ftap(zs, zm, causal=False)[0] for zs, zm in zip(sem_list, mot_list)]
    hm_all = [apply_ms_ftap(zs, zm, causal=False)[1] for zs, zm in zip(sem_list, mot_list)]
    fit_s1 = fit_asym_mil_fp64(torch.cat(hs_all, dim=0), lens, y_vid, device="cpu")
    fit_s2 = fit_asym_mil_fp64(torch.cat(hs_all, dim=0), lens, y_vid, device="cpu")
    assert fit_s1.converged and fit_s1.grad_norm < 1e-5
    assert float(np.max(np.abs(fit_s1.w - fit_s2.w))) == 0.0
    assert fit_s1.b == fit_s2.b

    # 3. Normal-whitened Bank G + exact zero positive leakage below q95
    bank_g = torch.from_numpy(rng.normal(size=(6, d_s)))
    vis_logits = [h @ torch.from_numpy(fit_s1.w) + fit_s1.b for h in hs_all]
    gate = NormalWhitenedPriorGate.fit(sem_list, vis_logits, y_vid, bank_g)
    low_s = torch.full((5,), -8.0, dtype=torch.float64)
    pos_tg = torch.full((5,), 3.5, dtype=torch.float64)
    assert torch.allclose(gate.apply_gate(low_s, pos_tg), low_s, atol=1e-12)

    # 4. Causal relative motion surge & causal denoise strict prefix invariance
    ss = vis_logits[1]
    fit_m = fit_asym_mil_fp64(torch.cat(hm_all, dim=0), lens, y_vid, device="cpu")
    sm = hm_all[1] @ torch.from_numpy(fit_m.w) + fit_m.b
    rc_full = rel_motion_surge(sm, ss, causal=True)
    dn_full = causal_denoise_1d(ss.sigmoid(), causal=True)
    for k in (1, 5, 9):
        assert torch.allclose(rel_motion_surge(sm[:k], ss[:k], causal=True), rc_full[:k], atol=1e-12)
        assert torch.allclose(causal_denoise_1d(ss[:k].sigmoid(), causal=True), dn_full[:k], atol=1e-12)

    # 5. Inner group folds + OOF-CRG 2-stream and 3-stream (audio) fit & predict
    folds = build_inner_group_folds(groups, y_vid, n_splits=4)
    assert len(folds) == 4
    for itr, iva in folds:
        assert set(groups[i] for i in itr).isdisjoint(set(groups[i] for i in iva))
    mot_logits = [h @ torch.from_numpy(fit_m.w) + fit_m.b for h in hm_all]
    crg2 = OOFCRGFusion.fit(vis_logits, mot_logits, y_vid, causal=False, device="cpu")
    p2 = crg2.predict_probs(vis_logits[0], mot_logits[0])
    assert p2.shape == vis_logits[0].shape and bool(((p2 >= 0) & (p2 <= 1)).all())
    assert crg2.tau99_oof is not None and 0.0 < crg2.tau99_oof < 1.0

    aud_logits = [0.5 * m + 0.1 for m in mot_logits]
    crg3 = OOFCRGFusion.fit(vis_logits, mot_logits, y_vid, causal=True, oof_aud=aud_logits, device="cpu")
    p3 = crg3.predict_probs(vis_logits[0], mot_logits[0], aud_logits[0])
    assert p3.shape == vis_logits[0].shape and len(crg3.w) == 6


def test_ms_asymlasp_released_checkpoints_sha256_and_finite():
    import gzip
    import hashlib
    import json
    from pathlib import Path

    from mosem_vad.artifacts import checkpoints_root, results_root

    repo_root = Path(__file__).resolve().parent.parent
    ckpt_root = checkpoints_root(repo_root)
    ms_dir = ckpt_root / "ms_asymlasp"
    lock_dir = results_root(repo_root) / "benchmark"
    lock_path = lock_dir / "protocol_lock.json"
    lock = None
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        kernel_receipt = json.loads((lock_dir / "kernel_provenance.json").read_bytes())
        source = gzip.decompress((lock_dir / "benchmark_kernel.py.gz").read_bytes())
        assert hashlib.sha256(source).hexdigest() == kernel_receipt["release_sha256"]
        assert kernel_receipt["original_sha256"] == lock["production_kernel_sha256"]
        master = json.loads((lock_dir / "benchmark_results.json").read_text(encoding="utf-8"))
        assert hashlib.sha256(lock_path.read_bytes()).hexdigest() == master["protocol_lock_sha256"]
        for filename, key in (
            ("selector_replay.json", "selector_sha256"),
            ("sh_content_split.json", "content_split_sha256"),
            ("../development/initial_protocol_lock.json", "archived_lock_sha256"),
        ):
            assert hashlib.sha256((lock_dir / filename).read_bytes()).hexdigest() == lock[key]

    sha_map = {}
    for line in (ckpt_root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        sha_map[rel.strip()] = digest.strip()

    npz_files = sorted(ms_dir.glob("*.npz"))
    assert len(npz_files) == 12
    for p in npz_files:
        rel = f"ms_asymlasp/{p.name}"
        assert rel in sha_map, f"Missing SHA256SUMS entry for {rel}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha_map[rel]
        stem = p.name.replace("_ms_asymlasp.npz", "")
        with np.load(p, allow_pickle=False) as z:
            if lock is not None:
                expected_layer = int(lock["selected_layers"][stem])
                assert int(z["layer"]) == expected_layer
            assert z["crg_off_w"].shape == (4,)
            assert z["crg_cau_w"].shape == (4,)
            assert z["W_g"].shape == (6, 6)
            for k in z.files:
                arr = z[k]
                if np.issubdtype(arr.dtype, np.number):
                    assert np.isfinite(arr).all(), f"Non-finite values in {p.name}:{k}"


def test_s_simple_top25_differs_from_max_pooling():
    """Verify s_simple.py uses exact Top-25% mean pooling (not np.max) matching Eq. 4 & benchmark."""
    from mosem_vad.s_simple import compute_s_simple_scores

    dim = 16
    d_dir = np.zeros(dim, dtype=np.float64)
    d_dir[0] = 1.0
    d_dir[1] = -1.0
    d_dir /= np.linalg.norm(d_dir)

    ortho = np.zeros(dim, dtype=np.float64)
    ortho[2] = 1.0
    ortho[3] = -1.0
    ortho /= np.linalg.norm(ortho)

    # Construct 12 videos (6 normal, 6 abnormal), each 12 clips (Top-25% = top 3 clips):
    # - Normal videos have ONE isolated outlier spike (+4.0) and 11 calm clips (-1.0) -> high MAX, low Top-25%!
    # - Abnormal videos have 4 sustained moderate-high clips (+2.0) and 8 calm clips (-1.0) -> lower MAX, higher Top-25%!
    # Result: Top-25% ROC-AUC = 1.00, whereas Max ROC-AUC = 0.00!
    videos, labels = [], []
    for i in range(12):
        y = int(i >= 6)
        seq = np.repeat((-1.0 * d_dir + 0.2 * ortho)[None, :], 12, axis=0)
        if y == 0:
            seq[0] = 4.0 * d_dir + 0.1 * ortho
        else:
            seq[3:7] = 2.0 * d_dir + 0.1 * ortho
        # Layer 0 = constant dummy, Layer 1 = test signal
        l0 = np.repeat(ortho[None, :], 12, axis=0) + 1e-3 * np.arange(12)[:, None]
        videos.append(np.stack([l0, seq], axis=1).astype(np.float32))
        labels.append(y)

    bank_d = np.stack([d_dir, d_dir], axis=0)
    best_layer, scores = compute_s_simple_scores(videos, labels, bank_d, layer_ids=[3, 24])
    assert best_layer == 24
    assert scores[1].vid_auc == 1.0
    assert scores[1].z_vid == 1.0


def test_oof_crg_long_bags_and_mixed_bags():
    """Verify OOFCRGFusion.fit consumes long_info (>1024 clips) and converges cleanly."""
    from mosem_vad.ms_asymlasp import OOFCRGFusion

    rng = np.random.default_rng(101)
    # 1. Pure long bags (two 1,025-clip bags > 1024 threshold!)
    s_norm = torch.from_numpy(rng.normal(-1.5, 0.5, size=1025))
    m_norm = torch.from_numpy(rng.normal(-1.5, 0.5, size=1025))
    s_abn = torch.from_numpy(rng.normal(-1.0, 0.5, size=1025))
    m_abn = torch.from_numpy(rng.normal(-1.0, 0.5, size=1025))
    s_abn[400:460] += 4.5
    m_abn[400:460] += 4.5

    crg_long = OOFCRGFusion.fit([s_norm, s_abn], [m_norm, m_abn], [0, 1], causal=False, device="cpu")
    assert crg_long.converged
    init_w = np.array([1.0, 0.5, 0.25, 0.25], dtype=np.float64)
    assert not np.allclose(crg_long.w, init_w, atol=1e-4), "Long bags were ignored (returned init weights)!"
    assert np.isfinite(crg_long.w).all() and np.isfinite(crg_long.b)

    # 2. Mixed short + long bags
    s_sh0 = torch.from_numpy(rng.normal(-1.5, 0.5, size=16))
    m_sh0 = torch.from_numpy(rng.normal(-1.5, 0.5, size=16))
    s_sh1 = torch.from_numpy(rng.normal(-1.0, 0.5, size=16))
    m_sh1 = torch.from_numpy(rng.normal(-1.0, 0.5, size=16))
    s_sh1[5:9] += 4.0
    m_sh1[5:9] += 4.0
    crg_mix = OOFCRGFusion.fit([s_sh0, s_sh1, s_norm, s_abn], [m_sh0, m_sh1, m_norm, m_abn], [0, 1, 0, 1], causal=False, device="cpu")
    assert crg_mix.converged and np.isfinite(crg_mix.w).all()


def test_online_causal_streaming_matches_batch_causal_and_inner_4fold_oof():
    """Verify O(R) OnlineCausalMSAsymLASP matches batch causal M5 to <= 1e-13 with inner 4-fold head OOF."""
    import math
    from torch.nn import functional as F
    from mosem_vad.ms_asymlasp import (
        NormalWhitenedPriorGate,
        OOFCRGFusion,
        OnlineCausalMSAsymLASP,
        build_inner_group_folds,
        fit_asym_mil_fp64,
        ms_bilateral_affinity,
    )

    rng = np.random.default_rng(2026)
    d_s, d_m = 20, 10
    sig_s = rng.normal(size=(d_s,)); sig_s /= np.linalg.norm(sig_s)
    sig_m = rng.normal(size=(d_m,)); sig_m /= np.linalg.norm(sig_m)
    bank_g = torch.from_numpy(rng.normal(size=(6, d_s)).astype(np.float64))

    sem_raw, mot_raw, y_vid, lens, groups = [], [], [], [], []
    for i in range(24):
        t = int(rng.integers(12, 22))
        y = int(i % 2 == 1)
        xs = rng.normal(0.0, 0.6, size=(t, d_s))
        xm = rng.normal(0.0, 0.6, size=(t, d_m))
        if y == 1:
            xs[4:8] += 2.5 * sig_s
            xm[4:8] += 2.5 * sig_m
        sem_raw.append(torch.from_numpy(xs))
        mot_raw.append(torch.from_numpy(xm))
        y_vid.append(y)
        lens.append(t)
        groups.append(f"src_{i // 2}")

    all_s = torch.cat(sem_raw, 0); mu_s, sd_s = all_s.mean(0), all_s.var(0, unbiased=False).clamp_min(1e-8).sqrt()
    all_m = torch.cat(mot_raw, 0); mu_m, sd_m = all_m.mean(0), all_m.var(0, unbiased=False).clamp_min(1e-8).sqrt()
    zs_tr = [((x - mu_s) / sd_s).clamp(-10.0, 10.0) for x in sem_raw]
    zm_tr = [((x - mu_m) / sd_m).clamp(-10.0, 10.0) for x in mot_raw]

    us_c, um_c, wc_list = [], [], []
    for zs, zm in zip(zs_tr, zm_tr):
        wmsc = ms_bilateral_affinity(zs, zm, 3.0, 0.45, 0.55, causal=True)
        wmc = ms_bilateral_affinity(zm, None, 2.0, 0.45, causal=True)
        wc_list.append(wmsc)
        us_c.append(F.normalize(wmsc @ zs, dim=-1, eps=1e-6) * math.sqrt(d_s))
        um_c.append(F.normalize(wmc @ zm, dim=-1, eps=1e-6) * math.sqrt(d_m))

    fit_sc = fit_asym_mil_fp64(torch.cat(us_c, 0), lens, y_vid, device="cpu")
    fit_mc = fit_asym_mil_fp64(torch.cat(um_c, 0), lens, y_vid, device="cpu")
    wsc, wmc = torch.from_numpy(fit_sc.w), torch.from_numpy(fit_mc.w)
    gate = NormalWhitenedPriorGate.fit(sem_raw, [u @ wsc + fit_sc.b for u in us_c], y_vid, bank_g)
    tg_list = [gate.prior_z(x, bank_g, w_mat=w) for x, w in zip(sem_raw, wc_list)]

    # Inner-fold head OOF refitting with shared transforms; outer cross-fitting is tested separately.
    folds = build_inner_group_folds(groups, y_vid, n_splits=4)
    oof_s, oof_m = [None] * len(y_vid), [None] * len(y_vid)
    for itr, iva in folds:
        yi = [y_vid[i] for i in itr]
        li = [lens[i] for i in itr]
        fsi = fit_asym_mil_fp64(torch.cat([us_c[i] for i in itr], 0), li, yi, device="cpu")
        fmi = fit_asym_mil_fp64(torch.cat([um_c[i] for i in itr], 0), li, yi, device="cpu")
        wsi, wmi = torch.from_numpy(fsi.w), torch.from_numpy(fmi.w)
        qsi = float(torch.quantile(torch.cat([(us_c[i] @ wsi + fsi.b).sigmoid() for i in itr if y_vid[i] == 0]), 0.95).item())
        gi = NormalWhitenedPriorGate(gate.g_loc, gate.w_white, gate.gp_mu, gate.gp_sd, qsi)
        for i in iva:
            oof_s[i] = gi.apply_gate(us_c[i] @ wsi + fsi.b, tg_list[i])
            oof_m[i] = um_c[i] @ wmi + fmi.b

    crg = OOFCRGFusion.fit(oof_s, oof_m, y_vid, causal=True, device="cpu")
    assert crg.converged

    # Include the first length past the historical CUDA softmax boundary.
    xs_te = torch.from_numpy(rng.normal(0.0, 0.7, size=(513, d_s)).astype(np.float64))
    xm_te = torch.from_numpy(rng.normal(0.0, 0.7, size=(513, d_m)).astype(np.float64))
    zs_te = ((xs_te - mu_s) / sd_s).clamp(-10.0, 10.0)
    zm_te = ((xm_te - mu_m) / sd_m).clamp(-10.0, 10.0)
    wmsc_te = ms_bilateral_affinity(zs_te, zm_te, 3.0, 0.45, 0.55, causal=True)
    wmc_te = ms_bilateral_affinity(zm_te, None, 2.0, 0.45, causal=True)
    hs_te = F.normalize(wmsc_te @ zs_te, dim=-1, eps=1e-6) * math.sqrt(d_s)
    hm_te = F.normalize(wmc_te @ zm_te, dim=-1, eps=1e-6) * math.sqrt(d_m)
    s_sem_te = gate.score(xs_te, hs_te @ wsc + fit_sc.b, bank_g, w_mat=wmsc_te)
    s_mot_te = hm_te @ wmc + fit_mc.b
    p_batch = crg.predict_probs(s_sem_te, s_mot_te).numpy()

    eng = OnlineCausalMSAsymLASP(
        mu_s=mu_s, sd_s=sd_s, mu_m=mu_m, sd_m=sd_m, bank_g=bank_g,
        g_loc=torch.from_numpy(gate.g_loc), w_white=torch.from_numpy(gate.w_white),
        gp_mu=gate.gp_mu, gp_sd=gate.gp_sd, wsc=wsc, bsc=fit_sc.b, q95_m1c=gate.q95_vis,
        wmc=wmc, bmc=fit_mc.b, crg_w=torch.from_numpy(crg.w), crg_b=crg.b,
        crg_stats={"mu_s": crg.mu_s, "sd_s": crg.sd_s, "q95_s": crg.q95_s, "mu_m": crg.mu_m, "sd_m": crg.sd_m, "q95_m": crg.q95_m, "mu_r": crg.mu_r, "sd_r": crg.sd_r},
    )
    p_online = np.array([eng.step(s, m) for s, m in zip(xs_te, xm_te)], dtype=np.float64)
    assert float(np.max(np.abs(p_online - p_batch))) < 1e-13
    eng.reset()
    eng.bsc = -10000.
    eng.crg_w.zero_()
    eng.crg_b = -10000.
    assert eng.step(xs_te[0], xm_te[0]) == 0.


def test_reencode_script_ffmpeg9_and_source_hash_invalidation(tmp_path):
    """Verify reencode_shanghaitech uses -fps_mode passthrough and content-hash cache invalidation."""
    from pathlib import Path
    import scripts.data.reencode_shanghaitech as reenc

    src_text = Path(reenc.__file__).read_text(encoding="utf-8")
    assert '"-vsync"' not in src_text
    assert '"-fps_mode"' in src_text
    assert '"-pattern_type"' not in src_text

    # Content hash changes when a frame file is added (e.g. 2 frames -> 3 frames)
    d = tmp_path / "01_001"
    d.mkdir()
    (d / "001.jpg").write_bytes(b"frame1")
    (d / "002.jpg").write_bytes(b"frame2")
    h2, l2 = reenc.source_content_sha256("jpeg", d)
    assert len(l2) == 2
    (d / "003.jpg").write_bytes(b"frame3")
    h3, l3 = reenc.source_content_sha256("jpeg", d)
    assert len(l3) == 3 and h3 != h2


def test_selfcontained_ms_asymlasp_npz_and_cli_infer(tmp_path):
    """Verify all 12 released MS-AsymLASP .npz checkpoints are self-contained and CLI infer works."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    from mosem_vad.ms_asymlasp import MSAsymLASPModel

    repo_root = Path(__file__).resolve().parents[1]
    ckpt_dir = repo_root / "checkpoints" / "ms_asymlasp"
    npz_files = sorted(ckpt_dir.glob("*_ms_asymlasp.npz"))
    assert len(npz_files) == 12

    for p in npz_files:
        m = MSAsymLASPModel.from_npz(p, device="cpu")
        assert m.bG.shape[0] == 6
        assert 0.0 < m.tau99_off < 1.0
        assert 0.0 < m.tau99_cau < 1.0

    qwen_ckpt = ckpt_dir / "qwen__ucf_ms_asymlasp.npz"
    model = MSAsymLASPModel.from_npz(qwen_ckpt, device="cpu")
    rng = np.random.default_rng(77)
    x_sem = rng.normal(0.0, 1.0, size=(30, int(model.mu_s.numel()))).astype(np.float32)
    x_mot = rng.normal(0.0, 1.0, size=(30, int(model.mu_m.numel()))).astype(np.float32)

    p_off = model.predict_offline(x_sem, x_mot)
    p_cau_full = model.predict_online_causal(x_sem, x_mot)
    p_cau_pref = model.predict_online_causal(x_sem[:15], x_mot[:15])
    assert p_off.shape == (30,) and np.all((p_off >= 0.0) & (p_off <= 1.0))
    assert float(np.max(np.abs(p_cau_full[:15] - p_cau_pref))) < 1e-13

    sem_p = tmp_path / "sem.npy"
    mot_p = tmp_path / "mot.npy"
    np.save(sem_p, x_sem)
    np.save(mot_p, x_mot)

    for extra in ([], ["--causal"]):
        proc = subprocess.run(
            [
                sys.executable,
                str(repo_root / "scripts" / "run_ms_asymlasp.py"),
                "infer",
                "--ckpt", str(qwen_ckpt),
                "--sem-npy", str(sem_p),
                "--mot-npy", str(mot_p),
                *extra,
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        assert out["num_clips"] == 30
        assert len(out["clip_scores"]) == 30
        expected = p_cau_full if extra else p_off
        assert float(np.max(np.abs(np.array(out["clip_scores"]) - expected))) < 1e-5
