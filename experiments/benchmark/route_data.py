"""Read the benchmark feature-cache layout relative to the supplied data root."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["MS_ASYMLASP_ROUTE"]).resolve()
BASE = ROOT.parent
CACHE = BASE / "qwen_bag_scale_20261121"
TIP = CACHE / "sci_q1_tip_upgrades"
SH_MEDIA = BASE / "shanghaitech_data/shanghaitech"
COMMON = {
    "qwen": (3, 10, 17, 24), "internvl3": (3, 10, 17, 24),
    "internvl25": (3, 11, 16, 18, 20, 24, 27, 28),
}
SIX = (3, 10, 14, 17, 21, 24)
DIRS = {
    ("qwen", "ucf"): (CACHE / "features", "", COMMON["qwen"]),
    ("qwen", "xd"): (CACHE / "sci_q1_xd_violence/features_train", "", COMMON["qwen"]),
    ("qwen", "sh"): (CACHE / "sci_q1_shanghaitech/features", "train_", SIX),
    ("internvl3", "ucf"): (TIP / "internvl_ucf/features", "train_", SIX),
    ("internvl3", "xd"): (TIP / "internvl_xd/features_train", "", COMMON["internvl3"]),
    ("internvl3", "sh"): (CACHE / "sci_q1_internvl_sh/features", "train_", SIX),
    ("internvl25", "ucf"): (TIP / "internvl25/ucf/features", "train_", COMMON["internvl25"]),
    ("internvl25", "xd"): (TIP / "internvl25/xd/features_train", "", COMMON["internvl25"]),
    ("internvl25", "sh"): (TIP / "internvl25/sh/features", "train_", COMMON["internvl25"]),
}
EXPECTED = {"ucf": 1316, "xd": 3953, "sh": 238}
SPLITS = {"ucf": "ucf_train1316_group5fold", "xd": "xd_train3953_group5fold", "sh": "sh_train238_loso"}

def digest_rows(values):
    raw = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_training_rows(dataset):
    result = read_json(ROOT / "splits" / ("admitted_train_" + dataset + ".json"))
    assert result["stage0_scope"] == "train_only"
    assert result["rows_digest"] == digest_rows(result["rows"])
    assert len(result["rows"]) == EXPECTED[dataset]
    return result["rows"]


def feature_path(backbone, dataset, row, reencoded=False):
    directory, prefix, _ = DIRS[(backbone, dataset)]
    if reencoded:
        assert dataset == "sh"
        directory = ROOT / "reencoded_sh" / ("features_" + backbone) / "train"
        prefix = ""
    vid = row["id"]
    if dataset == "xd":
        key = hashlib.sha1(vid.encode("utf-8")).hexdigest()[:12]
        cleaned = "".join(char if char.isalnum() or char in "._-" else "_" for char in vid)[:80]
        return directory / f"{key}__{cleaned}.npy"
    return directory / (prefix + vid + ".npy")
