"""Regression tests for source clocks, coordinate frames and publishing snapshots."""

import json
import tarfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import pytest

from src.adapters.base import BaseDatasetAdapter
from src.adapters.kitti import KittiAdapter
from src.adapters.nuscenes import NuScenesAdapter
from src.schema import TABLE_SCHEMAS, canonical_store_dir, initialize_store


def read(store, name):
    return pq.read_table(store / f"{name}.parquet").to_pylist()


def make_kitti(root):
    date = "2011_09_26"
    drive = date + "_drive_0009_sync"
    prefix = f"{date}/{drive}"
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(root / (date + "_calib.zip"), "w") as calib:
        calib.writestr(f"{date}/calib_imu_to_velo.txt", "R: 1 0 0 0 1 0 0 0 1\nT: 1 0 0")
    first = "2011-09-26 12:00:00.000000001"
    second = "2011-09-26 12:00:00.100000002"
    with ZipFile(root / (drive + ".zip"), "w") as files:
        files.writestr(f"{prefix}/oxts/timestamps.txt", f"{first}\n{second}\n")
        for i in range(2):
            files.writestr(f"{prefix}/oxts/data/{i:010}.txt", f"0 0 {i} 0 0 0" + " 0" * 24)
        files.writestr(f"{prefix}/velodyne_points/timestamps.txt", f"\n{second}\n")
        files.writestr(f"{prefix}/velodyne_points/data/0000000001.bin", bytes(16))
    with ZipFile(root / (drive.removesuffix("_sync") + "_tracklets.zip"), "w") as tracks:
        tracks.writestr(
            f"{prefix}/tracklet_labels.xml",
            """
        <boost_serialization><tracklets><item><objectType>Car</objectType>
        <first_frame>0</first_frame><h>2</h><w>3</w><l>4</l><poses><item>
        <tx>1</tx><ty>2</ty><tz>3</tz><rx>0</rx><ry>0</ry><rz>0</rz>
        </item></poses></item></tracklets></boost_serialization>""",
        )


def test_kitti_gaps_keep_index_and_labels(tmp_path):
    raw = tmp_path / "data_raw"
    make_kitti(raw / "kitti")
    store = canonical_store_dir("kitti", tmp_path)
    adapter = KittiAdapter(raw, store)
    adapter.ingest()
    frames = read(store, "frames")
    assert [r["timestamp_ns"] for r in frames] == [0, 100000001]
    assert np.array(frames[1]["ego_pose_4x4"]).reshape(4, 4)[:3, 3].tolist() == [-1, 0, 1]
    samples = read(store, "sensor_samples")
    assert len(samples) == 3
    (lidar,) = [s for s in samples if s["stream_id"] == "velodyne_points"]
    assert lidar["frame_id"] == frames[1]["frame_id"]
    (scan,) = [b for b in read(store, "blobs") if b["sample_id"] == lidar["sample_id"]]
    ref = scan["storage_ref"]
    with ZipFile(raw / ref["relative_path"]) as archive:
        assert sha256(archive.read(ref["archive_member"])).hexdigest() == scan["sha256"]
    (box,) = read(store, "annotations")
    assert box["frame_id"] == frames[0]["frame_id"]
    assert box["center_xyz"] == [1, 2, 4]
    assert box["size_lwh"] == [4, 3, 2]
    assert box["quaternion_xyzw"] == [0, 0, 0, 1]


def make_nuscenes(root, member="samples/LIDAR_TOP/a.bin"):
    one = {"token": "frame", "scene_token": "scene", "timestamp": 1580000000000123}
    pose = {"token": "pose", "rotation": [1, 0, 0, 1], "translation": [10, 10, 0]}
    key = {
        "token": "scan",
        "timestamp": one["timestamp"],
        "sample_token": "frame",
        "ego_pose_token": "pose",
        "calibrated_sensor_token": "cal",
        "filename": member,
        "is_key_frame": True,
    }
    tables = {
        "scene": [{"token": "scene", "name": "one", "log_token": "log", "nbr_samples": 1}],
        "sample": [one],
        "ego_pose": [pose],
        "sensor": [{"token": "lidar", "channel": "LIDAR_TOP", "modality": "lidar"}],
        "calibrated_sensor": [
            {"token": "cal", "rotation": [1, 0, 0, 0], "translation": [1, 2, 3], "sensor_token": "lidar"}
        ],
        "sample_data": [
            key,
            dict(
                key,
                token="sweep",
                timestamp=one["timestamp"] - 1000,
                filename="sweeps/LIDAR_TOP/b.bin",
                is_key_frame=False,
            ),
        ],
        "instance": [{"token": "track", "category_token": "class"}],
        "category": [{"token": "class", "name": "car"}],
        "sample_annotation": [
            {
                "token": "box",
                "sample_token": "frame",
                "instance_token": "track",
                "size": [2, 4, 1],
                "rotation": [1, 0, 0, 1],
                "translation": [10, 12, 0],
                "num_lidar_pts": 2,
            }
        ],
    }
    for name, rows in tables.items():
        path = root / "v1.0-mini" / (name + ".json")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(rows))
    for name in ["samples/LIDAR_TOP/a.bin", "sweeps/LIDAR_TOP/b.bin"]:
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(bytes(20))


@pytest.mark.parametrize("archived", [False, True])
def test_nuscenes_ego_transform_and_sweeps(tmp_path, archived):
    root = tmp_path / "data_raw" / "nuscenes"
    make_nuscenes(root)
    if archived:
        archive = root.parent / "nuscenes.tgz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(root, arcname=".")
        root = archive
    store = canonical_store_dir("nuscenes", tmp_path)
    NuScenesAdapter(root, store).ingest()
    (frame,) = read(store, "frames")
    assert frame["timestamp_ns"] == 1580000000000123000
    sweep, scan = read(store, "sensor_samples")
    assert sweep["frame_id"] == scan["frame_id"] == frame["frame_id"]
    assert scan["timestamp_ns"] - sweep["timestamp_ns"] == 1000000
    assert not sweep["is_key_frame"]
    assert scan["is_key_frame"]
    (ann,) = read(store, "annotations")
    assert ann["center_xyz"] == pytest.approx([2, 0, 0])
    assert ann["size_lwh"] == [4, 2, 1]
    assert ann["quaternion_xyzw"] == pytest.approx([0, 0, 0, 1])
    assert len(read(store, "sensors")) == 1
    assert len(read(store, "blobs")) == 2
    assert read(store, "qa_reports") == []


def test_failed_reingest_preserves_store(tmp_path):
    raw, store = tmp_path / "raw", tmp_path / "store"
    make_nuscenes(raw)
    adapter = NuScenesAdapter(raw, store)
    adapter.ingest()
    before = {f: f.read_bytes() for f in store.glob("*.parquet")}
    make_nuscenes(raw, "../../outside")
    with pytest.raises(ValueError, match="Invalid raw member"):
        adapter.ingest()
    assert all(f.read_bytes() == content for f, content in before.items())


def test_archive_cache_and_changed_source(tmp_path, monkeypatch):
    raw, store = tmp_path / "raw", tmp_path / "store"
    make_kitti(raw)
    adapter = KittiAdapter(raw, store)
    adapter.ingest()

    def detect_build(drives):
        raise RuntimeError("reading source")

    monkeypatch.setattr(adapter, "_collect", detect_build)
    adapter.ingest()
    with pytest.raises(RuntimeError, match="reading source"):
        adapter.ingest(force=True)
    next(raw.glob("*_sync.zip")).touch()
    with pytest.raises(RuntimeError, match="reading source"):
        adapter.ingest()


def test_new_adapter_is_isolated_from_p0(tmp_path):
    class ExtraAdapter(BaseDatasetAdapter):
        def ingest(self, max_scenes=1):
            initialize_store(self.store_dir)

    store = canonical_store_dir("extra_dataset", tmp_path)
    ExtraAdapter(tmp_path, store).ingest()
    assert {p.stem for p in store.glob("*.parquet")} == set(TABLE_SCHEMAS)
    assert not canonical_store_dir("kitti", tmp_path).exists()
    assert not canonical_store_dir("nuscenes", tmp_path).exists()


def test_failed_publication_rolls_back(tmp_path, monkeypatch):
    raw, store = tmp_path / "raw", tmp_path / "store"
    make_kitti(raw)
    initialize_store(store)
    replace = Path.replace

    def fail_on_frames(self, path):
        if self.name == "frames.parquet":
            raise OSError("injected I/O error")
        return replace(self, path)

    monkeypatch.setattr(Path, "replace", fail_on_frames)
    with pytest.raises(OSError, match="injected"):
        KittiAdapter(raw, store).ingest()
    for name in TABLE_SCHEMAS:
        assert read(store, name) == []


def test_two_datasets_cannot_share_a_store(tmp_path):
    raw, store = tmp_path / "raw", tmp_path / "store"
    make_kitti(raw)
    make_nuscenes(raw)
    KittiAdapter(raw, store).ingest()
    frames = read(store, "frames")
    with pytest.raises(ValueError, match="separate store_dir"):
        NuScenesAdapter(raw, store).ingest()
    assert read(store, "frames") == frames


@pytest.mark.parametrize(
    "table,key",
    [
        ("sensor_samples", "frame_id"),
        ("sensor_samples", "calibration_id"),
        ("annotations", "frame_id"),
        ("blobs", "sample_id"),
    ],
)
def test_broken_links_rejected_before_writes(tmp_path, monkeypatch, table, key):
    raw, store = tmp_path / "raw", tmp_path / "store"
    make_nuscenes(raw)
    adapter = NuScenesAdapter(raw, store)
    data = adapter._collect(raw, 1)
    data[table][0][key] = "orphan"
    monkeypatch.setattr(adapter, "_collect", lambda root, limit: data)
    with pytest.raises(ValueError):
        adapter.ingest()
    assert not list(store.glob("*.parquet"))


def test_missing_output_triggers_rebuild(tmp_path):
    raw, store = tmp_path / "raw", tmp_path / "store"
    make_kitti(raw)
    adapter = KittiAdapter(raw, store)
    adapter.ingest()
    (store / "blobs.parquet").unlink()
    adapter.ingest()
    assert len(read(store, "blobs")) == 3


def test_concurrent_writer_rejected(tmp_path):
    raw, store = tmp_path / "raw", tmp_path / "store"
    make_kitti(raw)
    (store / ".ingest.lock").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="already being written"):
        KittiAdapter(raw, store).ingest()
    assert (store / ".ingest.lock").is_dir()
