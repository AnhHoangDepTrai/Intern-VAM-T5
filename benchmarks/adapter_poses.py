"""Compare pose kernels on raw P0 values. All disk I/O is outside the timed region."""

import json
import tarfile
from importlib.metadata import distribution
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from pyquaternion import Quaternion

from src.adapters.kitti import oxts_poses
from src.adapters.nuscenes import transforms_wxyz


def compare(label, reference, batch):
    expected = reference()
    actual = batch()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
    samples = {reference: [], batch: []}
    for i in range(7):
        for method in (reference, batch) if i % 2 else (batch, reference):
            start = perf_counter()
            method()
            samples[method].append(1000 * (perf_counter() - start))
    baseline = median(samples[reference])
    elapsed = median(samples[batch])
    print(
        f"{label} ({len(expected)} poses), max error {abs(expected - actual).max():.3g}, "
        f"median {baseline:.3f} ms vs {elapsed:.3f} ms, {baseline / elapsed:.2f}x"
    )


def compare_kitti():
    # Load the installed geometry helpers without importing tracking or visualization.
    package = distribution("pykitti")
    library = run_path(str(package.locate_file("pykitti/utils.py")))
    packet_type = library["OxtsPacket"]
    compute_pose = library["pose_from_oxts_packet"]
    assemble = library["transform_from_rot_trans"]
    drives = []
    for path in sorted(Path("data_raw/kitti").glob("*_sync.zip")):
        with ZipFile(path) as archive:
            drives.append(
                [
                    list(map(float, archive.read(name).split()))
                    for name in sorted(archive.namelist())
                    if "/oxts/data/" in name and name.endswith(".txt")
                ]
            )

    def reference():
        matrices = []
        for rows in drives:
            scale = np.cos(np.deg2rad(rows[0][0]))
            for i, row in enumerate(rows):
                rotation, position = compute_pose(packet_type(*row), scale)
                if i == 0:
                    origin = position
                matrices.append(assemble(rotation, position - origin))
        return np.asarray(matrices)

    compare(
        f"pykitti {package.version}",
        reference,
        lambda: np.concatenate([oxts_poses(rows) for rows in drives]),
    )


def compare_nuscenes():
    package = distribution("nuscenes-devkit")
    geometry = run_path(str(package.locate_file("nuscenes/utils/geometry_utils.py")))
    transform = geometry["transform_matrix"]
    with tarfile.open("data_raw/nuscenes.tgz", "r|gz") as archive:
        entry = next(m for m in archive if m.name.endswith("/ego_pose.json"))
        poses = json.load(archive.extractfile(entry))
    rotations = [p["rotation"] for p in poses]
    translations = [p["translation"] for p in poses]

    def reference():
        return np.array([transform(t, Quaternion(q)) for t, q in zip(translations, rotations)])

    compare(
        f"nuscenes-devkit {package.version}", reference, lambda: transforms_wxyz(rotations, translations)
    )


if __name__ == "__main__":
    compare_kitti()
    compare_nuscenes()
