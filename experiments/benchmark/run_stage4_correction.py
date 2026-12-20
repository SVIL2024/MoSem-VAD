"""Regenerate the released benchmark protocol, twelve cells and analyses."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from mosem_vad import ms_asymlasp as ms
from mosem_vad.artifacts import results_root
from mosem_vad.s_simple import compute_s_simple_scores


BACKBONES = ("qwen", "internvl3", "internvl25")
DATASETS = (("sh", False), ("sh", True), ("ucf", False), ("xd", False))
ARMS = ("B2_S2", "B4_MLP_4M", "Single_MLLM_AsymLASP",
        "M2_Joint_MSFTAP_FP64", "M4_MS_AsymLASP_Full", "M5_MS_AsymLASP_Causal")
FULL = "M4_MS_AsymLASP_Full"
CAUSAL = "M5_MS_AsymLASP_Causal"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, payload):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_npz(path, **payload):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def cell_key(bb, ds, encoded):
    return f"{bb}__{ds}{'_reencoded' if encoded else ''}"


def configure(route, output):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["MS_ASYMLASP_ROUTE"] = str(route)
    os.environ["MS_ASYMLASP_OUTPUT"] = str(output)
    import run_stage4_master as master
    import run_stage4_finish as finish

    if master.ROOT.resolve() != route:
        raise ValueError("The archived data adapter does not resolve to --route.")
    master.OUT_DIR = finish.OUT_DIR = output
    master.PRED_DIR = finish.PRED_DIR = output / "predictions"
    master.CKPT_DIR = output / "checkpoints"

    return master, finish


def lock(route, output, master):
    lock_file = output / "protocol_lock.json"
    if lock_file.exists():
        raise FileExistsError(lock_file)
    old = results_root(Path(__file__).resolve().parents[2]) / "development"
    receipt = old / "sh_reencode_437_manifest.json"
    manifest = read_json(receipt)["videos"]
    by_hash = defaultdict(list)
    for row in manifest:
        if row["frames"] != row["original_frames"] or not row["exact_match"]:
            raise ValueError(f"Unexpected frame count for {row['id']}")
        by_hash[row["mp4_sha256"]].append(row)
    duplicates = [r for runs in by_hash.values() if len(runs) > 1 for r in runs]
    expected = {("train", "06_010"), ("test", "06_011"),
                ("test", "08_0058"), ("test", "08_0158")}
    if {(r["split"], r["id"]) for r in duplicates} != expected:
        raise ValueError("Content duplicates have changed. Audit the source and annotations.")
    train_ids = sorted(r["id"] for r in manifest if r["split"] == "train")
    test_ids = sorted(r["id"] for r in manifest if r["split"] == "test")
    excluded = {"06_011": "byte-identical to training video 06_010",
                "08_0058": "same JPEG sequence as 08_0158, conflicting frame masks",
                "08_0158": "same JPEG sequence as 08_0058, conflicting frame masks"}
    if len(train_ids) != len(set(train_ids)) or len(test_ids) != len(set(test_ids)):
        raise ValueError("Duplicate identifiers in media manifest")
    if len(train_ids) != 238 or len(test_ids) != 199 or set(train_ids) & set(test_ids):
        raise ValueError("Unexpected official split")
    split_file = output / "sh_content_split.json"
    write_json(split_file, {
        "archive_manifest_sha256": sha256(receipt),
        "train_ids": train_ids,
        "official_test_ids": test_ids,
        "content_disjoint_test_ids": [v for v in test_ids if v not in excluded],
        "test_exclusions": excluded,
        "criterion": "Exact content groups verified against the raw AVI/JPEG files. "
                     "Retain the training copy across splits and quarantine all disputed test masks.",
        "timing": "Post hoc correction after official test access.",
    })

    selection = {}
    for bb in BACKBONES:
        layers = master.rd.COMMON[bb]
        priors = torch.load(route / "results" / f"generic_priors_{bb}.pt",
                            weights_only=True, map_location="cpu")["D"].numpy()
        for ds, encoded in DATASETS:
            rows = master.rd.load_training_rows(ds)
            if ds == "sh" and sorted(r["id"] for r in rows) != train_ids:
                raise ValueError("SH training axis disagrees with the frozen split")
            storage = master.rd.DIRS[bb, ds][2]
            if encoded:
                storage = master.rd.SIX if bb in ("qwen", "internvl3") else layers
            columns = [storage.index(layer) for layer in layers]
            videos = [np.ascontiguousarray(np.load(
                master.rd.feature_path(bb, ds, row, reencoded=encoded),
                allow_pickle=False, mmap_mode="r",
            )[:, columns, :]) for row in rows]
            chosen, scores = compute_s_simple_scores(videos, [r["label"] for r in rows], priors, layers)
            key = cell_key(bb, ds, encoded)
            selection[key] = {"layer": chosen, "n_train": len(rows),
                              "scores": [vars(s) for s in scores]}
            print(f"Selector {key}: L{chosen} from {len(rows)} training videos", flush=True)
    scores_file = output / "selector_replay.json"
    write_json(scores_file, selection)
    archived_lock = read_json(old / "initial_protocol_lock.json")
    selected = {key: v["layer"] for key, v in selection.items()}
    if selected != archived_lock["selected_layers"]:
        raise ValueError("Selection drift requires review before test access")
    write_json(lock_file, {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Corrective rerun of already exposed test sets",
        "archived_lock_sha256": sha256(old / "initial_protocol_lock.json"),
        "content_split_sha256": sha256(split_file),
        "selector_sha256": sha256(scores_file),
        "production_kernel_sha256": sha256(Path(ms.__file__)),
        "selector_rule": "LN0 eps 1e-5; training cosine z-score; mean top ceil(T/4); "
                         "multiply rectified video AUC by temporal variance fraction; tie: smaller layer",
        "selected_layers": selected, "hyperparameters": archived_lock["hyperparameters"],
    })


def checkpoint(fitted):
    payload = {k: fitted[k] for k in ms.MSAsymLASPModel.REQUIRED_KEYS if k in fitted}
    for mode, arm in (("off", FULL), ("cau", CAUSAL)):
        params = fitted[f"crg_{mode}_params"]
        payload[f"crg_{mode}_w"] = np.array(params["w"], dtype=np.float64)
        payload[f"crg_{mode}_b"] = params["b"]
        payload[f"crg_{mode}_norm_stats"] = np.array(
            [params[k] for k in ("mu_s", "sd_s", "q95_s", "mu_m", "sd_m", "q95_m", "mu_r", "sd_r")],
            dtype=np.float64,
        )
        payload[f"tau99_{mode}"] = fitted["taus"][arm]
    return {k: v.cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
            for k, v in payload.items()}


def compare(master, probs, test, indices, taus, pairs):
    masks, spans, groups = ([test[k][i] for i in indices] for k in ("masks", "spans", "groups"))
    selected = {k: [v[i] for i in indices] for k, v in probs.items()}
    metric = {k: master.eval_official_metrics(v, masks, spans, tau99=taus[k])
              for k, v in selected.items()}
    boot = {}
    for arm in pairs:
        boot[arm] = {
            measure: master.paired_group_bootstrap(selected[FULL], selected[arm], masks, spans, groups,
                                                   metric=measure)
            for measure in ("auc", "ap")
        }
        delta = [100 * (master.roc_auc_score(y, a) - master.roc_auc_score(y, b))
                 for y, a, b in zip(masks, master.expand_clip_scores(selected[FULL], spans),
                                    master.expand_clip_scores(selected[arm], spans))
                 if y.min() < y.max()]
        if len(set(groups)) != len(groups):
            raise ValueError("Video bootstrap assumes distinct groups")
        rng = np.random.default_rng(20261201)
        means = rng.choice(delta, size=(1000, len(delta)), replace=True).mean(axis=1)
        boot[arm]["within"] = {"delta": float(np.mean(delta)),
                               "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
                               "n_mixed": len(delta)}
    return {"n_videos": len(indices), "metrics": metric, "bootstrap": boot}


def run_cell(output, master, finish, key, lock_data, split):
    bb, suffix = key.split("__")
    encoded = suffix == "sh_reencoded"
    ds = "sh" if encoded else suffix
    layer = lock_data["selected_layers"][key]
    banks = master.load_banks(bb)
    if bb == "internvl25":
        full_layers = master.rd.COMMON[bb]
        keep = tuple(l for l in full_layers if l in {3, 11, 20, 28, layer})
        train = finish.load_train_subset_layers(bb, ds, keep, encoded)
        test = finish.load_test_subset_layers(bb, ds, keep, encoded)
        master.rd.COMMON[bb] = keep
        banks = {k: v[[full_layers.index(l) for l in keep]] for k, v in banks.items()}
    else:
        train = master.load_train_dataset(bb, ds, encoded)
        test = master.load_official_test_dataset(bb, ds, encoded)
    if ds == "sh":
        if sorted(test["ids"]) != split["official_test_ids"]:
            raise ValueError("SH test axis disagrees with the frozen split")
        if sorted(r["id"] for r in train["rows"]) != split["train_ids"]:
            raise ValueError("SH train axis disagrees with the frozen split")

    result, probs, fitted = master.fit_and_predict_cell(bb, ds, encoded, layer, train, test, banks)
    payload = checkpoint(fitted)
    model = ms.MSAsymLASPModel(payload, device=str(master.DEVICE))
    parity = {"offline": 0.0, "streaming": 0.0, "videos": []}
    longest = sorted(range(len(test["ids"])), key=lambda i: len(test["mllm"][i]))[-2:]
    for i in sorted(set([0, *longest])):
        x = test["mllm"][i][:, fitted["l_idx"], :]
        z = test["vmae"][i]
        parity["offline"] = max(parity["offline"], float(np.max(abs(model.predict_offline(x, z) - probs[FULL][i]))))
        # Streaming on CPU is faster at one clip per step.
        cpu = ms.MSAsymLASPModel(payload, device="cpu")
        parity["streaming"] = max(parity["streaming"], float(np.max(abs(cpu.predict_online_causal(x, z) - probs[CAUSAL][i]))))
        parity["videos"].append({"id": test["ids"][i], "clips": len(x)})
    if max(parity["offline"], parity["streaming"]) > 1e-10:
        raise RuntimeError(f"Batch/inference parity failed for {key}: {parity}")
    result["published_parity"] = parity
    result["taus"] = fitted["taus"]
    if ds == "sh":
        pairs = ("B2_S2", "B4_MLP_4M")
        result["official_199"] = compare(master, probs, test, range(len(test["ids"])), fitted["taus"], pairs)
        indices = [i for i, vid in enumerate(test["ids"]) if vid in split["content_disjoint_test_ids"]]
        result["content_disjoint_196"] = compare(master, probs, test, indices, fitted["taus"], pairs)

    write_npz(output / "checkpoints" / f"{key}_ms_asymlasp.npz", **payload)
    write_npz(output / "predictions" / f"{key}_preds.npz", ids=np.array(test["ids"]),
              clip_counts=np.array([len(x) for x in test["spans"]], dtype=np.int32),
              **{k: np.concatenate(v, dtype=np.float64) for k, v in probs.items()})
    write_json(output / "cells" / f"{key}.json", result)
    print(f"Verified {key} with max parity errors {parity}", flush=True)


def test_metadata(master, finish, ds):
    if ds != "ucf":
        return finish.load_test_metadata_only(ds)
    rows = read_json(master.BENCH / "ucf_test_axis.json")["rows"]
    lock_data = read_json(master.BENCH / "ucf_label_lock.json")
    ids, masks, spans, groups = [], [], [], []
    for r in rows:
        vid, n = r["id"], int(r["frames"])
        ids.append(vid)
        mask = np.zeros(n, dtype=np.uint8)
        for start, end in lock_data["intervals"][vid]:
            mask[start:end] = 1
        masks.append(mask)
        spans.append(np.minimum(24, n - np.arange(0, n, 24)))
        groups.append(lock_data["bootstrap_groups"][vid])
    return dict(ids=ids, masks=masks, spans=spans, groups=groups)


def load_predictions(output, key, meta):
    with np.load(output / "predictions" / f"{key}_preds.npz", allow_pickle=False) as z:
        if list(z["ids"]) != meta["ids"] or list(z["clip_counts"]) != [len(s) for s in meta["spans"]]:
            raise ValueError(f"Prediction axis mismatch for {key}")
        cuts = np.cumsum(z["clip_counts"])[:-1]
        return {k: np.split(z[k], cuts) for k in z.files if k not in ("ids", "clip_counts")}


def combine(output, master, finish, lock_data, split):
    import control_metrics as audit

    results = {"protocol_lock_sha256": sha256(output / "protocol_lock.json"),
               "selected_layers": lock_data["selected_layers"], "part1_official": {},
               "part1_content_disjoint": {}, "paired_controls": {},
               "part4_issue3_sh199_paired": {}, "part4_issue3_sh196_paired": {}}
    sh_bundle = {}
    for ds in ("sh", "ucf", "xd"):
        meta = test_metadata(master, finish, ds)
        for bb in BACKBONES:
            for encoded in ((False, True) if ds == "sh" else (False,)):
                key = cell_key(bb, ds, encoded)
                m = read_json(output / "cells" / f"{key}.json")
                results["part1_official"][key] = m
                if ds == "sh":
                    results["part1_content_disjoint"][key] = m["content_disjoint_196"]
                if ds == "sh" and not encoded:
                    continue
                indices = [i for i, v in enumerate(meta["ids"]) if
                           ds != "sh" or v in split["content_disjoint_test_ids"]]
                axis = {k: [meta[k][i] for i in indices] for k in ("ids", "masks", "spans", "groups")}
                data = load_predictions(output, key, meta)
                probs = {k: [data[k][i] for i in indices] for k in (*ARMS, "Single_Motion_AsymMIL")}
                masks, spans, groups = (axis[k] for k in ("masks", "spans", "groups"))
                pairs = ((FULL, "B2_S2"), (FULL, "B4_MLP_4M"),
                         (FULL, "Single_MLLM_AsymLASP"), (CAUSAL, FULL))
                results["paired_controls"][key] = {
                    "paired_within_bootstrap": {
                        f"{a}_vs_{b}": audit.paired_within_bootstrap(probs[a], probs[b], masks, spans, groups)
                        for a, b in pairs
                    },
                    "pooled_auc_pair_decomposition": {
                        FULL: audit.decompose_pooled_auc_pairs(probs[FULL], masks, spans)
                    },
                    "equal_operating_points": {
                        k: audit.compute_equal_operating_points(probs[k], masks, spans, tau99=m["taus"][k])
                        for k in (FULL, CAUSAL)
                    },
                }
                if ds == "sh":
                    scenes = [vid.split("_", 1)[0] for vid in axis["ids"]]
                    results["paired_controls"][key]["scene_cluster_sensitivity"] = {
                        b: {
                            "ap": master.paired_group_bootstrap(probs[FULL], probs[b], masks, spans, scenes, metric="ap"),
                            "within": audit.paired_within_bootstrap(probs[FULL], probs[b], masks, spans, scenes),
                        }
                        for b in ("B2_S2", "B4_MLP_4M")
                    }
                    if not sh_bundle:
                        sh_bundle = {
                            "ids": np.asarray(axis["ids"]), "groups": np.asarray(groups),
                            "clip_counts": np.array([len(s) for s in spans], dtype=np.int32),
                            "mask_lens": np.array([len(y) for y in masks], dtype=np.int32),
                            "mask_concat": np.concatenate(masks), "spans_concat": np.concatenate(spans),
                        }
                    for k in ARMS:
                        sh_bundle[f"{bb}__{k}"] = np.concatenate(probs[k])
                    orig = load_predictions(output, cell_key(bb, ds, False), meta)
                    for part, ii in (("part4_issue3_sh199_paired", list(range(len(meta["ids"])))),
                                     ("part4_issue3_sh196_paired", indices)):
                        yy, sp, gr = ([meta[k][i] for i in ii] for k in ("masks", "spans", "groups"))
                        results[part][bb] = {}
                        for k in ("Canon4_AllLayers", *ARMS):
                            a, b = [data[k][i] for i in ii], [orig[k][i] for i in ii]
                            results[part][bb][k] = {
                                "pooled_auc": master.paired_group_bootstrap(a, b, yy, sp, gr, metric="auc"),
                                "pooled_ap": master.paired_group_bootstrap(a, b, yy, sp, gr, metric="ap"),
                                "video_within": audit.paired_within_bootstrap(a, b, yy, sp, gr),
                            }
                print(f"Bootstraps and operating points {key}", flush=True)
    write_npz(output / "sh196_h264_replay_bundle.npz", **sh_bundle)
    write_json(output / "benchmark_results.json", results)


def calibrate(output, master, finish, key, lock_data, split):
    from scripts.run_ms_asymlasp import outer_calibration

    bb, ds = key.split("__")
    encoded = ds == "sh_reencoded"
    if encoded:
        ds = "sh"
    layer = lock_data["selected_layers"][key]
    train = finish.load_train_subset_layers(bb, ds, [layer], encoded)
    dev = master.DEVICE
    sem = [torch.as_tensor(x[:, 0], dtype=torch.float64, device=dev) for x in train["mllm"]]
    mot = [torch.as_tensor(x, dtype=torch.float64, device=dev) for x in train["vmae"]]
    groups = [r.get("scene", r["group"]) for r in train["rows"]]
    bank = torch.nn.functional.normalize(master.load_banks(bb)["G"][master.rd.COMMON[bb].index(layer)], dim=-1)
    taus, folds = outer_calibration(sem, mot, train["y"], groups, bank, layer, 4, 4, dev)
    meta = test_metadata(master, finish, ds)
    data = load_predictions(output, key, meta)
    m = read_json(output / "cells" / f"{key}.json")
    axis = [i for i, v in enumerate(meta["ids"]) if ds != "sh" or v in split["content_disjoint_test_ids"]]
    masks, spans = ([meta[k][i] for i in axis] for k in ("masks", "spans"))
    result = {"n_videos": len(axis), "folds": folds, "scores": {}}
    for mode, arm in (("off", FULL), ("cau", CAUSAL)):
        scores = [data[arm][i] for i in axis]
        result["scores"][mode] = {
            "inner_head_oof": master.eval_official_metrics(scores, masks, spans, m["taus"][arm]),
            "outer_group_crossfit": master.eval_official_metrics(scores, masks, spans, taus[mode]),
        }
    (output / "calibration").mkdir(exist_ok=True)
    write_json(output / "calibration" / f"{key}.json", result)
    print(f"Outer calibration {key}: {taus}", flush=True)


def auxiliary(output, master, finish, lock_data):
    """Rerun the XD prevalence, transfer, clean CV and audio blocks on the safe path."""
    summary = read_json(output / "benchmark_results.json")
    layers = lock_data["selected_layers"]
    banks = {bb: master.load_banks(bb) for bb in BACKBONES}
    xd_meta = test_metadata(master, finish, "xd")
    for bb in BACKBONES:
        load_predictions(output, cell_key(bb, "xd", False), xd_meta)
    if "part3_critical2_xd_audit" not in summary:
        summary["part3_critical2_xd_audit"] = finish.run_critical2_fixed(summary, xd_meta)
        write_json(output / "benchmark_results.json", summary)
    transfer = summary.setdefault("part2_cross_transfer", {})
    for bb in BACKBONES:
        for source, target in (("ucf", "xd"), ("xd", "ucf")):
            key = f"{bb}__{source}_to_{target}"
            if key not in transfer:
                layer = layers[f"{bb}__{source}"]
                data = finish.load_train_subset_layers(bb, source, [layer])
                fit = finish.fit_single_layer_source(bb, source, layer, data, banks[bb])
                del data
                test = finish.load_test_subset_layers(bb, target, [layer])
                transfer[key] = master.eval_cross_transfer(bb, source, target, fit, test)
                write_json(output / "benchmark_results.json", summary)
                del fit, test
                torch.cuda.empty_cache()
    if "part5_xd_5fold_cv" not in summary:
        summary["part5_xd_5fold_cv"] = finish.run_xd_5fold_cv_lean(layers, banks)
        write_json(output / "benchmark_results.json", summary)
    if "part5_xd_audio_3mod" not in summary:
        summary["part5_xd_audio_3mod"] = finish.run_xd_audio_3mod_lean(layers, banks, xd_meta)
        write_json(output / "benchmark_results.json", summary)
