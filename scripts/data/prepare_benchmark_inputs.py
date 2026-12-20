"""Prepare the released metadata and mount aligned feature arrays for a benchmark refit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mosem_vad.artifacts import results_root

PACKAGE = results_root(REPO) / "benchmark/refit_inputs.zip"


def unpack_metadata(workspace, package=PACKAGE):
    digest, filename = package.with_suffix(".sha256").read_text().split()
    if filename != package.name or hashlib.sha256(package.read_bytes()).hexdigest() != digest:
        raise ValueError("benchmark metadata archive checksum mismatch")
    with zipfile.ZipFile(package) as bundle:
        for name in bundle.namelist():
            target = workspace / name
            if workspace not in target.resolve().parents:
                raise ValueError(f"Unexpected package path: {name}")
            data = bundle.read(name)
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError(f"Existing metadata differs: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                temp.write(data)
            os.replace(temp.name, target)
        return json.loads(bundle.read("feature_layout.json"))


def mount_arrays(workspace, features, spec, copy_files):
    rows = json.loads((workspace / spec["manifest"]).read_bytes())[spec["rows_key"]]
    target_dir = workspace / spec["destination"]
    target_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        vid = row["id"]
        source = features / spec["input"] / (vid + ".npy")
        shape = np.load(source, allow_pickle=False, mmap_mode="r").shape
        tail = (len(spec["layers"]), spec["width"]) if spec["layers"] else (spec["width"],)
        if shape[1:] != tail or shape[0] < 1:
            raise ValueError(f"{source}: expected [T, {tail}], got {shape}")
        if spec["split"] == "test" and shape[0] != (row["frames"] + 23) // 24:
            raise ValueError(f"{source}: clip count disagrees with the official frame count")
        if spec["split"] == "train" and "indices" in row and shape[0] != len(row["indices"]):
            raise ValueError(f"{source}: clip count disagrees with the admitted training indices")
        stem = spec["prefix"] + vid
        if spec["hashed"]:
            prefix = hashlib.sha1(vid.encode("utf-8")).hexdigest()[:12]
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in vid)[:80]
            stem = prefix + "__" + safe
        target = target_dir / (stem + ".npy")
        if target.exists():
            if target.samefile(source) or (copy_files and files_equal(source, target)):
                continue
            raise FileExistsError(f"Existing feature has a different source: {target}")
        if copy_files:
            with tempfile.NamedTemporaryFile(dir=target_dir, delete=False) as temp:
                with source.open("rb") as reader:
                    shutil.copyfileobj(reader, temp)
            os.replace(temp.name, target)
        else:
            try:
                os.link(source, target)
            except OSError:
                target.symlink_to(source)
    return len(rows)


def files_equal(first, second):
    if first.stat().st_size != second.stat().st_size:
        return False
    with first.open("rb") as left, second.open("rb") as right:
        while True:
            block = left.read(1024 * 1024)
            if block != right.read(1024 * 1024):
                return False
            if not block:
                return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="Prepared benchmark input directory")
    parser.add_argument("--features", type=Path, help="Root with flat-named arrays in the documented stream folders")
    parser.add_argument("--package", type=Path, default=PACKAGE, help="Path to refit_inputs.zip metadata archive")
    parser.add_argument("--copy", action="store_true", help="Copy arrays on systems without hard or symbolic links")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    layout = unpack_metadata(workspace, args.package.resolve())
    if args.features:
        root = args.features.resolve()
        for spec in layout:
            count = mount_arrays(workspace, root, spec, args.copy)
            print(f"{spec['input']}: {count} arrays")
    else:
        print(f"Extraction folders and layer order: {workspace / 'feature_layout.json'}")
    print(f"Refit data root: {workspace / 'benchmark'}")


if __name__ == "__main__":
    main()
