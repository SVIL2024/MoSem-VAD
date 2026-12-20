"""Benchmark the shipped FP64 causal head on the locked InternVL3/UCF clip axis."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mosem_vad import ms_asymlasp


LAYERS = (3, 10, 14, 17, 21, 24)
DURATION = 24
TOLERANCE = 1e-10


def digest(path):
    with Path(path).open("rb") as stream:
        value = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
        return value.hexdigest()


def apply_bands(features, values, sigma_t, sigma_f, motion=None, sigma_m=None):
    """Compute only causal lag diagonals. Each output includes the diagonal."""
    radius = math.ceil(3.5 * sigma_t)
    clips = len(features)
    radii = range(min(clips, radius + 1))
    bands = features.new_full((clips, len(radii)), -torch.inf)
    unit = F.normalize(features, dim=1, eps=1e-6)
    unit_motion = F.normalize(motion, dim=1, eps=1e-6) if motion is not None else None
    for lag in radii:
        end = clips - lag
        distance = (1 - (unit[lag:] * unit[:end]).sum(1)).clamp_min(0)
        log_affinity = -0.5 * ((lag / sigma_t) ** 2 + (distance / sigma_f).square())
        if unit_motion is not None:
            distance_m = (1 - (unit_motion[lag:] * unit_motion[:end]).sum(1)).clamp_min(0)
            log_affinity -= 0.5 * (distance_m / sigma_m).square()
        bands[lag:, lag] = log_affinity
    weights = bands.softmax(dim=1)
    filtered = torch.zeros_like(values)
    for lag in radii:
        filtered[lag:] += weights[lag:, lag, None] * values[:clips - lag]
    return filtered


def batch_score(engine, semantic, motion, dense=False):
    """Full causal scoring with either the shipped dense kernel or lag diagonals."""
    zs = ((semantic - engine.mu_s) / engine.sd_s).clamp(-10, 10)
    zm = ((motion - engine.mu_m) / engine.sd_m).clamp(-10, 10)
    unit = F.normalize(F.layer_norm(semantic, (engine.d_s,), eps=1e-5), dim=1, eps=1e-6)
    primitive_scores = (unit @ engine.bank_g.T - engine.g_loc) @ engine.w_white
    prior = (torch.logsumexp(2 * primitive_scores, dim=1) - math.log(len(engine.bank_g))) / 2
    prior = (prior - engine.gp_mu) / engine.gp_sd
    values = torch.cat((zs, prior[:, None]), dim=1)
    if dense:
        hs_prior = ms_asymlasp.ms_bilateral_affinity(zs, zm, 3., .45, .55, causal=True) @ values
        hm = ms_asymlasp.ms_bilateral_affinity(zm, None, 2., .45, causal=True) @ zm
    else:
        hs_prior = apply_bands(zs, values, 3., .45, zm, .55)
        hm = apply_bands(zm, zm, 2., .45)
    hs = F.normalize(hs_prior[:, :-1], dim=1, eps=1e-6) * math.sqrt(engine.d_s)
    hm = F.normalize(hm, dim=1, eps=1e-6) * math.sqrt(engine.d_m)
    sem_raw = hs @ engine.wsc + engine.bsc
    mot = hm @ engine.wmc + engine.bmc
    tg = hs_prior[:, -1]
    p = sem_raw.sigmoid()
    up = ((p - engine.q95_m1c) / max(1 - engine.q95_m1c, 1e-6)).clamp_min(0)
    sem = sem_raw + engine.gamma * (up * tg.clamp_min(0) + p * (1 - p) * tg.clamp_max(0))

    # Two signed log-prefix sums implement the weighted motion baseline independently
    # of the online engine's scalar rescaling recurrence.
    log_den = torch.logcumsumexp(-sem, 0)
    pos = torch.logcumsumexp(-sem + mot.clamp_min(0).log(), 0)
    neg = torch.logcumsumexp(-sem + (-mot).clamp_min(0).log(), 0)
    rel = mot - torch.exp(pos - log_den) + torch.exp(neg - log_den)
    stats = engine.st
    sem_z = (sem - stats["mu_s"]) / stats["sd_s"]
    mot_z = (mot - stats["mu_m"]) / stats["sd_m"]
    rel_z = (rel - stats["mu_r"]) / stats["sd_r"]
    agree = torch.minimum((sem_z - stats["q95_s"]).clamp_min(0), (mot_z - stats["q95_m"]).clamp_min(0))
    prob = (torch.stack((sem_z, mot_z, rel_z, agree), dim=1) @ engine.crg_w + engine.crg_b).sigmoid()
    return F.conv1d(F.pad(prob.view(1, 1, -1), (4, 0)), engine.k_cau.view(1, 1, -1)).flatten()


def clip_features(root, video, layer):
    sem_path = root / "internvl3" / "ucf" / "test" / f"{video}.npy"
    mot_path = root / "motion" / "ucf" / "test" / f"{video}.npy"
    semantic = np.load(sem_path, mmap_mode="r", allow_pickle=False)
    motion = np.load(mot_path, mmap_mode="r", allow_pickle=False)
    if semantic.ndim != 3 or semantic.shape[1] != len(LAYERS) or motion.shape != (len(semantic), 768):
        raise ValueError(f"Incompatible frozen features for {video}: {semantic.shape}, {motion.shape}")
    return np.ascontiguousarray(semantic[:, LAYERS.index(layer), :]), np.array(motion)


def stream_scores(engine, semantic, motion):
    engine.reset()
    return np.asarray([engine.step(x, y) for x, y in zip(semantic, motion)], dtype=np.float64)


def measure_step(engine, semantic, motion, repeats, sync):
    engine.reset()
    for x, y in zip(semantic[:64], motion[:64]):
        engine.step(x, y)
    sync()
    samples = []
    for _ in range(repeats):
        engine.reset()
        for x, y in zip(semantic, motion):
            sync()
            before = perf_counter_ns()
            engine.step(x, y)
            sync()
            samples.append((perf_counter_ns() - before) / 1e6)
    p50, p95 = np.percentile(samples, [50, 95])
    return {"p50_ms_clip": float(p50), "p95_ms_clip": float(p95), "samples_ms": samples}


def measure_memory(engine, semantic, motion):
    methods = {
        "stateful": lambda x, y: stream_scores(engine, x, y),
        "dense_batch": lambda x, y: batch_score(engine, x, y, dense=True),
        "banded_batch": lambda x, y: batch_score(engine, x, y),
    }
    rows = {}
    for clips in (100, 500, 2000):
        x, y = semantic[:clips], motion[:clips]
        reference = methods["banded_batch"](x, y).cpu().numpy()
        row = {}
        for key, score in methods.items():
            value = score(x, y)
            value = value.cpu().numpy() if isinstance(value, torch.Tensor) else value
            error = float(np.max(np.abs(value - reference)))
            if not math.isfinite(error) or error > TOLERANCE:
                raise AssertionError(f"{key} T={clips} failed parity: {error}")
            peaks = []
            for _ in range(3):
                engine.reset()
                torch.cuda.synchronize()
                baseline = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                result = score(x, y)
                torch.cuda.synchronize()
                peaks.append(torch.cuda.max_memory_allocated() - baseline)
                del result
            row[key] = {"peak_mib": float(np.median(peaks)) / 2**20, "peaks_bytes": peaks,
                        "max_abs_diff": error}
        rows[str(clips)] = row
        print("MEMORY", clips, json.dumps(row), flush=True)
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--axis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    rows = json.loads(args.axis.read_bytes())["rows"]
    counts = [(int(row["frames"]) + DURATION - 1) // DURATION for row in rows]
    if (len({r["id"] for r in rows}), sum(counts), max(counts)) != (290, 46460, 4500):
        raise ValueError("Expected the locked UCF-290 axis, 46,460 clips, maximum 4,500 clips.")
    model = ms_asymlasp.MSAsymLASPModel.from_npz(args.checkpoint, "cuda")
    engine = model.make_online_engine()
    if model.layer != 24 or engine.d_s != 3584 or engine.d_m != 768:
        raise ValueError("Expected the locked InternVL3/UCF RGB checkpoint.")
    metadata = {
        "start_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        "cpu_threads": torch.get_num_threads(), "dtype": "float64",
        "script_sha256": digest(__file__), "engine_source_sha256": digest(ms_asymlasp.__file__),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": digest(args.checkpoint),
        "axis": str(args.axis), "axis_sha256": digest(args.axis), "aligned_root": str(args.aligned_root),
    }
    print("METADATA", json.dumps(metadata), flush=True)
    parity = []
    fingerprint = sha256()
    for row, expected in zip(rows, counts):
        video = row["id"]
        s, m = clip_features(args.aligned_root, video, model.layer)
        if len(s) != expected:
            raise ValueError(f"Clip-axis mismatch for {video}: {len(s)} vs {expected}")
        fingerprint.update(video.encode("utf-8"))
        fingerprint.update(s.tobytes())
        fingerprint.update(m.tobytes())
        x = torch.as_tensor(s, device="cuda", dtype=torch.float64)
        y = torch.as_tensor(m, device="cuda", dtype=torch.float64)
        online = stream_scores(engine, x, y)
        batch = batch_score(engine, x, y).cpu().numpy()
        error = float(np.max(np.abs(online - batch)))
        if not math.isfinite(error) or error > TOLERANCE:
            raise AssertionError(f"FP64 parity failed for {video}: {error}")
        parity.append({"id": video, "clips": len(s), "max_abs_diff": error})
        print("PARITY", len(parity), video, len(s), format(error, ".17g"), flush=True)
    engine.reset()
    del x, y

    longest = rows[int(np.argmax(counts))]["id"]
    s, m = clip_features(args.aligned_root, longest, model.layer)
    timing = {"id": longest, "prefix_clips": 256, "repeats": 5, "warmup_clips": 64}
    timing["cpu"] = measure_step(
        ms_asymlasp.MSAsymLASPModel.from_npz(args.checkpoint, "cpu").make_online_engine(),
        torch.as_tensor(s[:256], dtype=torch.float64), torch.as_tensor(m[:256], dtype=torch.float64),
        timing["repeats"], lambda: None,
    )
    x = torch.as_tensor(s[:2000], device="cuda", dtype=torch.float64)
    y = torch.as_tensor(m[:2000], device="cuda", dtype=torch.float64)
    timing["gpu"] = measure_step(engine, x[:256], y[:256], timing["repeats"], torch.cuda.synchronize)
    for device in ("cpu", "gpu"):
        print("TIMING", device, timing[device]["p50_ms_clip"], timing[device]["p95_ms_clip"], flush=True)
    memory = measure_memory(engine, x, y)
    result = {
        "metadata": {**metadata, "feature_slices_sha256": fingerprint.hexdigest(),
                     "finish_utc": datetime.now(timezone.utc).isoformat()},
        "equivalence": {"comparison": "stateful vs banded causal batch on CUDA",
                        "tolerance": TOLERANCE, "videos_passed": len(parity), "videos": len(rows),
                        "clips": sum(counts), "longest_clips": max(counts),
                        "max_abs_diff": max(r["max_abs_diff"] for r in parity), "per_video": parity},
        "latency": timing,
        "memory": {"unit": "MiB", "id": longest, "statistic": "median of three peak deltas",
                   "scope": "incremental peak allocated, frozen inputs and head constants resident",
                   "by_length": memory},
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("COMPLETE", args.output, digest(args.output), flush=True)


if __name__ == "__main__":
    main()
