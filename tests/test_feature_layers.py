"""Check that the decoder layer requested by the CLI is the one actually scored."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from scripts import run_ms_asymlasp as cli


def _cache(tmp_path, xs, metadata=None, xm=None):
    sem, mot = tmp_path / "sem.npy", tmp_path / "mot.npy"
    np.save(sem, xs)
    np.save(mot, np.ones((len(xs), 2)) if xm is None else xm)
    if metadata is not None:
        sem.with_suffix(".json").write_text(json.dumps(metadata))
    return sem, mot


def _run(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["run_ms_asymlasp.py", *map(str, args)])
    cli.main()
    return json.loads(capsys.readouterr().out)


def test_infer_scores_checkpoint_layer_in_both_modes(tmp_path, monkeypatch, capsys):
    ckpt = Path(cli.REPO) / "checkpoints/ms_asymlasp/qwen__ucf_ms_asymlasp.npz"
    model = cli.MSAsymLASPModel.from_npz(ckpt, device="cpu")
    assert model.layer == 24
    rng = np.random.default_rng(77)
    xs = rng.normal(size=(12, 4, model.mu_s.numel())).astype(np.float32)
    xm = rng.normal(size=(12, model.mu_m.numel())).astype(np.float32)
    layers = [3, 10, 17, 24]
    sem, mot = _cache(tmp_path, xs, {"layers": layers, "contract": {"layers": layers}}, xm)
    args = ["infer", "--ckpt", ckpt, "--sem-npy", sem, "--mot-npy", mot]
    for mode, predict in [([], model.predict_offline), (["--causal"], model.predict_online_causal)]:
        out = _run(monkeypatch, capsys, *args, *mode)
        assert out["layer"] == 24 and out["layer_index"] == 3
        assert out["layer_metadata_verified"] is True
        np.testing.assert_allclose(out["clip_scores"], predict(xs[:, 3, :], xm), rtol=0, atol=1e-13)
        assert not np.allclose(out["clip_scores"], predict(xs[:, 0, :], xm))
    with pytest.raises(ValueError, match="layer 24 requires index 3"):
        _run(monkeypatch, capsys, *args, "--layer-index", 0)


@pytest.mark.parametrize("metadata, error", [
    ({"layers": [1, 2]}, "absent"),
    ({"layers": [3, 24], "contract": {"layers": [24, 3]}}, "conflicting"),
    ({"identity": {"layers": [24, 24]}}, "distinct"),
    ({"layers": [24]}, "distinct"),
    ({"layers": ["3", 24]}, "distinct"),
    ({"layers": [True, 24]}, "distinct"),
    ({"layers": None}, "distinct"),
    ([], "metadata object"),
])
def test_reject_inconsistent_layer_receipt(tmp_path, metadata, error):
    paths = _cache(tmp_path, np.ones((4, 2, 3)), metadata)
    with pytest.raises(ValueError, match=error):
        cli.load_aligned_features(*paths, layer_id=24, layer_index=1)


def test_unverified_slot_must_be_explicit_for_3d_only(tmp_path):
    xs = np.arange(24).reshape(4, 2, 3)
    sem, mot = _cache(tmp_path, xs)
    with pytest.raises(ValueError, match="--layer-index"):
        cli.load_aligned_features(sem, mot, layer_id=24)
    for index in (-1, 2):
        with pytest.raises(ValueError, match="outside"):
            cli.load_aligned_features(sem, mot, layer_id=24, layer_index=index)
    actual, _, slot, verified = cli.load_aligned_features(sem, mot, 1, layer_id=24, return_selection=True)
    np.testing.assert_array_equal(actual, xs[:, 1, :])
    assert slot == 1 and not verified

    np.save(sem, xs[:, 1, :])
    actual, _, slot, verified = cli.load_aligned_features(sem, mot, layer_id=24, return_selection=True)
    np.testing.assert_array_equal(actual, xs[:, 1, :])
    assert slot is None and not verified
    sem.with_suffix(".json").write_text('{"layers":[24]}')
    assert cli.load_aligned_features(sem, mot, 0, layer_id=24, return_selection=True)[2:] == (None, True)
    with pytest.raises(ValueError, match="absent"):
        cli.load_aligned_features(sem, mot, layer_id=3)
    with pytest.raises(ValueError, match="outside"):
        cli.load_aligned_features(sem, mot, 1, layer_id=24)


def test_training_maps_layer_per_video_before_fitting(tmp_path, monkeypatch, capsys):
    sem, mot = tmp_path / "semantic", tmp_path / "motion"
    sem.mkdir()
    mot.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text('[{"id":"a","label":0},{"id":"b","label":1}]')
    np.save(tmp_path / "bank.npy", np.ones((6, 3)))
    for vid, key, layers in [("a", "contract", [3, 24]), ("b", "identity", [24, 3])]:
        np.save(sem / f"{vid}.npy", np.broadcast_to(np.array(layers)[None, :, None], (4, 2, 3)))
        (sem / f"{vid}.json").write_text(json.dumps({key: {"layers": layers}}))
        np.save(mot / f"{vid}.npy", np.zeros((4, 2)))

    def check_fit(sem_raw, mot_raw, labels, groups, bank_g, layer, folds, device):
        assert layer == 24
        assert all((x == 24).all() for x in sem_raw)
        return {"layer": layer}, {}

    monkeypatch.setattr(cli, "fit_model", check_fit)
    args = ["train", "--train-manifest", manifest, "--mllm-dir", sem, "--motion-dir", mot,
            "--bank-g-npy", tmp_path / "bank.npy", "--layer-id", 24,
            "--out-ckpt", tmp_path / "model.npz", "--device", "cpu"]
    out = _run(monkeypatch, capsys, *args)
    assert out["layer"] == 24
    assert out["layer_selections"] == [
        {"layer_index": i, "layer_metadata_verified": True, "videos": 1} for i in (1, 0)
    ]
    with pytest.raises(ValueError, match="layer 24 requires index 0"):
        _run(monkeypatch, capsys, *args, "--layer-index", 1)
