"""Checks for the MSAD Supplementary Section S-V replay."""

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.verify.replay_msad_sensitivity import pair_matrix, replay


def test_msad_video_pairs_match_explicit_frame_resampling():
    # A mixed clip, tied scores across videos, a repeated video and an omitted one.
    scores = np.array([0.7, 0.2, 0.7, 0.6])
    pos, neg = np.array([2, 0, 1, 3]), np.array([1, 2, 2, 0])
    video = np.array([0, 0, 1, 2])
    pairs = pair_matrix(scores, pos, neg, video, 3)
    for w in (np.array([2, 1, 0]), np.array([1, 2, 2])):
        p, n = pos * w[video], neg * w[video]
        labels = np.r_[np.ones(p.sum()), np.zeros(n.sum())]
        replicated = np.r_[np.repeat(scores, p), np.repeat(scores, n)]
        auc = (w @ pairs @ w) / (p.sum() * n.sum())
        np.testing.assert_allclose(auc, roc_auc_score(labels, replicated))


def test_msad_supplementary_sensitivities():
    report = replay()
    assert report["iso_bmff_videos"] == 165
    assert report["iso_bmff_abnormal_videos"] == 120
    assert report["iso_bmff_normal_videos"] == 45
    assert report["original_frames"] == 146015
    assert report["trimmed_frames"] == 146012
    assert report["negative_tail_frames_removed"] == {"Assault_8": 1, "Robbery_29": 2}
    assert report["backbone_variant_pairs"] == 42
    for bb, expected in (
        ("qwen", [85.33, 85.75, 85.53, 88.47]),
        ("internvl3", [90.61, 89.93, 89.86, 91.67]),
        ("internvl25", [87.92, 88.30, 88.20, 90.16]),
    ):
        row = report["iso_bmff_auc_pct"][bb]
        assert [round(row[k], 2) for k in ("Single-MLLM", "Dual-MLP", "Dual-Conv1D", "MoSem-VAD")] == expected
    shifts = report["max_abs_trim_shift_pp"]
    np.testing.assert_allclose(
        [shifts["pooled_auc"], shifts["pooled_ap"], shifts["video_within"]],
        [0.000546672, 0.001265771, 0.031068431], rtol=0, atol=1e-9,
    )
    ci = report["qwen_offline_minus_bag_only_auc"]
    np.testing.assert_allclose(ci["ci95_1000_pp"], [0.00259681, 0.18486353], atol=1e-8)
    np.testing.assert_allclose(ci["ci95_100000_pp"], [-0.00110787, 0.19149106], atol=1e-8)
