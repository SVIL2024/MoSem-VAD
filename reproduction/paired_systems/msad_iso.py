"""Reproduce the retrospective MSAD MP4 comparisons from compact fixed scores."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent / 'inputs'
ARMS = ('G_gated', 'Joint_concat', 'P_gated', 'P_ungated', 'Single_Motion_locked', 'Single_MLLM_locked')
MODELS = ('qwen', 'internvl3', 'internvl25')


def compact(source, manifest):
    arrays = {}
    for model in MODELS:
        file = source / f'{model}__msad_step10.npz'
        manifest['msad/' + file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        with np.load(file) as raw:
            if model == MODELS[0]:
                ids = raw['ids']
            np.testing.assert_array_equal(ids, raw['ids'])
            for field in ('positive_frames', 'negative_frames', 'clip_counts', 'iso_mask'):
                np.testing.assert_array_equal(arrays.setdefault(field, raw[field]), raw[field])
            for arm in ARMS:
                arrays[f'{model}_{arm}'] = raw[arm]
    np.savez_compressed(ROOT / 'msad.npz', **arrays)


def auc_replicates(scores, pos, neg, group, w, denom):
    # K[i,j] counts correctly ordered frame pairs with positive video i and
    # negative video j. A tied score receives half credit, even across videos.
    k = w.shape[1]
    matrix = np.zeros((k, k))
    for j in range(k):
        keep = (group == j) & (neg > 0)
        indices = np.flatnonzero(keep)
        if not len(indices):
            continue
        order = indices[np.argsort(scores[indices])]
        curve = np.r_[0., np.cumsum(neg[order])]
        left = curve[np.searchsorted(scores[order], scores, 'left')]
        right = curve[np.searchsorted(scores[order], scores, 'right')]
        matrix[:, j] = np.bincount(group, weights=pos * (left + right) / 2, minlength=k)
    return 100 * np.einsum('ij,ij->i', w @ matrix, w) / denom


def replay():
    meta = json.loads((ROOT / 'msad_step10_summary.json').read_bytes())
    draws = meta['n_boot']
    assert draws == 50000
    rng = np.random.default_rng(meta['boot_seed'])
    rng.multinomial(240, np.full(240, 1/240), draws)  # same draw order as the parent run
    w = np.vstack((np.ones((1, 165)), rng.multinomial(165, np.full(165, 1/165), draws)))
    with np.load(ROOT / 'msad.npz') as z:
        counts = z['clip_counts']
        iso = z['iso_mask'].astype(bool)
        assert len(iso) == 240 and iso.sum() == 165
        mask = np.repeat(iso, counts)
        grp = np.repeat(np.arange(165), counts[iso])
        p, n = z['positive_frames'][mask], z['negative_frames'][mask]
        assert (p.sum(), n.sum()) == (33739, 56166)
        denom = (w @ np.bincount(grp, weights=p)) * (w @ np.bincount(grp, weights=n))
        assert (denom > 0).all()
        for model in MODELS:
            record = meta['backbones'][model]
            for arm in ARMS[:4]:
                a = auc_replicates(z[f'{model}_{arm}'][mask], p, n, grp, w, denom)
                if arm == 'G_gated':
                    full = a
                    continue
                delta = full - a
                row = record['paired_50k']['G_gated_minus_' + arm]['iso_auc']
                observed = np.r_[delta[0], np.percentile(delta[1:], [2.5, 97.5])]
                np.testing.assert_allclose(observed, [row['estimate'], *row['ci95_pct']], atol=1e-8, rtol=0)
                print(model, arm, *observed)


if __name__ == '__main__':
    replay()
