"""Refit the released benchmark arms from the frozen benchmark caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parents[1]
sys.path.insert(0, str(REPO / "src"))
from mosem_vad.artifacts import checkpoints_root, results_root
PANELS = tuple(bb + "__" + ds for bb in ("qwen", "internvl3", "internvl25")
               for ds in ("ucf", "xd", "sh", "sh_reencoded"))
PRIMARY = tuple(key for key in PANELS if not key.endswith("__sh"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", type=Path, required=True, help="benchmark cache tree, as described in the README")
    parser.add_argument("--output", type=Path, required=True, help="A separate fit-output directory")
    parser.add_argument("--audio-zip", type=Path, help="XD VGGish feature archive for auxiliary/all")
    parser.add_argument("--phase", choices=("all", "lock", "cell", "combine", "attribution", "calibrate", "auxiliary"), default="all")
    parser.add_argument("--panel", choices=PANELS)
    args = parser.parse_args()
    route, output = args.route.resolve(), args.output.resolve()
    if not route.is_dir():
        parser.error(f"Cache directory does not exist: {route}")
    if args.phase in ("cell", "attribution", "calibrate"):
        if not args.panel or (args.phase != "cell" and args.panel not in PRIMARY):
            parser.error("Select an applicable --panel for this phase")
    elif args.panel:
        parser.error("--panel applies to cell, attribution and calibrate")
    for protected in (route, results_root(REPO), checkpoints_root(REPO)):
        if output == protected or protected in output.parents or output in protected.parents:
            parser.error("Use a separate fit-output directory outside input data and distributed results")
    if args.phase in ("all", "lock") and output.exists() and any(output.iterdir()):
        parser.error("Start a new lock in an empty directory; use a named phase to resume an existing fit")
    if args.phase in ("all", "auxiliary"):
        audio = (args.audio_zip or route / "vggish-features.zip").resolve()
        if not audio.is_file():
            parser.error(f"Missing XD audio features: {audio}")
        os.environ["MS_ASYMLASP_AUDIO"] = str(audio)
    output.mkdir(parents=True, exist_ok=True)
    if args.phase == "all":
        # The historical InternVL2.5 cell narrows its layer map. Isolate cells in fresh processes.
        def run(phase, panel=None):
            command = [sys.executable, __file__, "--route", str(route), "--output", str(output), "--phase", phase]
            if panel:
                command.extend(["--panel", panel])
            if args.audio_zip:
                command.extend(["--audio-zip", str(args.audio_zip.resolve())])
            subprocess.run(command, check=True)
        run("lock")
        for panel in PANELS:
            run("cell", panel)
        run("combine")
        for panel in PRIMARY:
            run("attribution", panel)
            run("calibrate", panel)
        run("auxiliary")
        return

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path[:0] = [str(REPO / "src"), str(REPO), str(BENCH_DIR)]
    import torch
    import run_stage4_correction as correction
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    for name in ("checkpoints", "predictions", "cells"):
        (output / name).mkdir(exist_ok=True)
    master, finish = correction.configure(route, output)
    if args.phase == "lock":
        correction.lock(route, output, master)
        return
    lock = json.loads((output / "protocol_lock.json").read_bytes())
    for key, path in (("production_kernel_sha256", Path(correction.ms.__file__)),
                      ("selector_sha256", output / "selector_replay.json"),
                      ("content_split_sha256", output / "sh_content_split.json")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != lock[key]:
            raise ValueError(f"Locked input changed: {path.name}")
    split = json.loads((output / "sh_content_split.json").read_bytes())
    if args.phase == "cell":
        correction.run_cell(output, master, finish, args.panel, lock, split)
    elif args.phase == "combine":
        correction.combine(output, master, finish, lock, split)
    elif args.phase == "calibrate":
        correction.calibrate(output, master, finish, args.panel, lock, split)
    elif args.phase == "attribution":
        from run_stage4_attribution import run_attribution
        run_attribution(master, master.rd, finish, output, lock, split, args.panel)
    else:
        correction.auxiliary(output, master, finish, lock)


if __name__ == "__main__":
    main()
