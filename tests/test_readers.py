"""Kiểm thử giao diện TV1 từ metadata Parquet tới byte đưa cho codec và QA."""

import tarfile
from hashlib import sha256
from zipfile import ZipFile

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zstandard as zstd

from src.adapters.kitti import KittiAdapter
from src.adapters.nuscenes import NuScenesAdapter
from src.io import DatasetReader, PayloadReader
from src.schema import TABLE_SCHEMAS, canonical_store_dir
from tests.test_adapters import make_kitti, make_nuscenes, read


def write_rows(store, name, rows):
    pq.write_table(pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS[name]), store / f"{name}.parquet")


def test_zip_and_derived_qa(tmp_path):
    raw = tmp_path / "data_raw"
    make_kitti(raw / "kitti")
    store = canonical_store_dir("kitti", tmp_path)
    KittiAdapter(raw, store).ingest()
    blobs = pq.read_table(store / "blobs.parquet").to_pylist()
    source = next(b for b in blobs if b["encoding"] == "kitti_f32x4")
    path = tmp_path / "data_unified/blobs/kitti/ảnh thử.zst"
    path.parent.mkdir(parents=True)
    encoded = zstd.ZstdCompressor().compress(bytes(16))
    path.write_bytes(encoded)
    derived = dict(
        source,
        blob_id="compressed",
        derived_from_blob_id=source["blob_id"],
        storage_ref={"root": "blobs", "relative_path": "kitti/ảnh thử.zst"},
        sha256=sha256(encoded).hexdigest(),
        codec="zstd",
    )
    write_rows(store, "blobs", blobs + [derived])
    write_rows(
        store,
        "qa_reports",
        [
            {
                "qa_result_id": str(i),
                "run_id": "r",
                "rule_id": "hash",
                "stage": "post",
                "severity": "ERROR",
                "status": "FAIL",
                "blob_id": "compressed",
            }
            for i in range(2)
        ],
    )
    with DatasetReader(store) as reader:
        (scene,) = reader.list_scenes()
        frames = list(reader.iter_frames(scene))
        assert len(reader.get_annotations(frames[0]["frame_id"])) == 1
        assert len(list(reader.iter_samples(scene))) == 3
        assert len(list(reader.iter_samples(scene, version="all"))) == 4
        (row,) = reader.iter_samples(scene, streams="velodyne_points")
        assert row["frame_index"] == 1
        assert reader.get_calibration(row["calibration_id"])["modality"] == "lidar"
        assert reader.read_blob(row["blob_id"]) == bytes(16)
        (item,) = reader.iter_payloads(scene, version="derived")
        assert zstd.ZstdDecompressor().decompress(item[1]) == reader.read_blob(row["blob_id"])
        assert len(list(reader.iter_qa_reports(scene_id=scene, frame_id=row["frame_id"]))) == 2
        assert not list(reader.iter_qa_reports(frame_id=frames[0]["frame_id"]))
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="SHA-256"):
            reader.read_blob("compressed")


@pytest.mark.parametrize("archive", [True, False])
def test_payload_order_and_nullable_links(tmp_path, archive, monkeypatch):
    raw = tmp_path / "data_raw"
    root = raw / "nuscenes"
    make_nuscenes(root)
    if archive:
        path = raw / "nuscenes.tgz"
        with tarfile.open(path, "w:gz") as tar:
            tar.add(root, arcname=".")
        root = path
    store = canonical_store_dir("nuscenes", tmp_path)
    NuScenesAdapter(root, store).ingest()
    samples = pq.read_table(store / "sensor_samples.parquet").to_pylist()
    samples[0].update(frame_id=None, calibration_id=None)
    write_rows(store, "sensor_samples", samples)
    calls = []
    original = tarfile.open

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(tarfile, "open", count)
    with DatasetReader(store) as reader:
        (scene,) = reader.list_scenes()
        result = list(reader.iter_payloads(scene, streams=iter(["LIDAR_TOP"])))
        assert [r["source_sample_id"] for r, _ in result] == ["sweep", "scan"]
        assert result[0][0]["frame_index"] is None
        assert result[0][0]["modality"] is None
        assert result[1][0]["frame_timestamp_ns"] == result[1][0]["timestamp_ns"]
        assert all(data == bytes(20) for _, data in result)
        assert reader.read_blob(result[0][0]["blob_id"]) == bytes(20)
        assert len(calls) == int(archive)
        with pytest.raises(KeyError):
            reader.read_blob("unknown")


@pytest.mark.parametrize(
    "bad",
    [
        {"root": "external"},
        {"relative_path": "../a"},
        {"relative_path": "/tmp/a"},
        {"archive_member": "../../a"},
        {"relative_path": "C:/a"},
    ],
)
def test_unsafe_refs(tmp_path, bad):
    ref = {"root": "raw", "relative_path": "a.zip", **bad}
    with PayloadReader(tmp_path) as reader, pytest.raises(ValueError):
        reader.read(ref, "")


@pytest.fixture
def store(tmp_path):
    raw = tmp_path / "data_raw"
    make_kitti(raw / "kitti")
    path = canonical_store_dir("kitti", tmp_path)
    KittiAdapter(raw, path).ingest()
    return path


# A. Từ chối kho không nhất quán trước khi downstream nhận mẫu đầu tiên.
@pytest.mark.parametrize("case", ["missing_field", "wrong_type", "wrong_unit", "null_key", "zero_bytes"])
def test_incompatible_table(store, case):
    path = store / "frames.parquet"
    table = pq.read_table(path)
    if case == "missing_field":
        table = table.drop(["source_frame_id"])
    elif case == "wrong_type":
        table = table.set_column(5, "timestamp_ns", table["timestamp_ns"].cast(pa.string()))
    elif case == "wrong_unit":
        table = table.replace_schema_metadata({**table.schema.metadata, b"timestamp_unit": b"ms"})
    elif case == "null_key":
        table = table.set_column(0, "frame_id", pa.array([None, "x"]))
    if case == "zero_bytes":
        path.write_bytes(b"")
    else:
        pq.write_table(table, path)
    with pytest.raises(ValueError):
        DatasetReader(store)


@pytest.mark.parametrize("table", ["sensor_samples", "sensors", "annotations", "frames", "blobs"])
def test_duplicate_id(store, table):
    rows = read(store, table)
    write_rows(store, table, rows + [rows[0]])
    with pytest.raises(ValueError, match=f"Duplicate primary key: {table}"):
        DatasetReader(store)


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("sensor_samples", "scene_id"),
        ("sensor_samples", "sensor_id"),
        ("annotations", "sample_id"),
        ("blobs", "derived_from_blob_id"),
        ("blobs", "sample_id"),
    ],
)
def test_reader_catches_invalid_links_after_ingest(store, table, column):
    rows = read(store, table)
    rows[0][column] = "unknown"
    write_rows(store, table, rows)
    with pytest.raises(ValueError, match=f"Invalid reference in {table}"):
        DatasetReader(store)


def test_partial_publication(store):
    (store / ".ingest.lock").mkdir()
    with pytest.raises(RuntimeError, match="Ingest"):
        DatasetReader(store)


def test_sample_label_does_not_repeat_payload(store):
    samples = read(store, "sensor_samples")
    first = samples[0]
    labels = read(store, "annotations")
    extra = dict(
        labels[0], annotation_id="new", frame_id=None, sample_id=first["sample_id"], class_name="Xe lạ"
    )
    write_rows(store, "annotations", labels + [extra])
    with DatasetReader(store) as reader:
        pending = reader.iter_samples(first["scene_id"])
        sample = next(pending)
        assert len(reader.get_annotations(sample["frame_id"])) == 2
        (label,) = reader.get_annotations(sample_id=sample["sample_id"])
        assert label["class_name"] == "Xe lạ"
        assert len(list(pending)) == len(samples) - 1


def test_missing_original_visible_to_qa(store):
    write_rows(store, "blobs", [])
    with DatasetReader(store) as reader:
        (scene,) = reader.list_scenes()
        assert [s["blob_id"] for s in reader.iter_samples(scene)] == [None] * 3
        assert not list(reader.iter_samples(scene, version="derived"))
        with pytest.raises(FileNotFoundError, match="Missing payload"):
            next(reader.iter_payloads(scene))


# B. Reader không tự lọc điểm bất thường trước khi QA có thể đếm chúng.
@pytest.mark.parametrize("x", [float("nan"), float("inf"), float("-inf"), 501.0, 1.25])
def test_single_lidar_point_preserved(tmp_path, x):
    point = np.array([[x, 1, 0, 0.5]], dtype="<f4")
    data = point.tobytes()
    (tmp_path / "scan.bin").write_bytes(data)
    with PayloadReader(tmp_path) as reader:
        out = reader.read({"root": "raw", "relative_path": "scan.bin"}, sha256(data).hexdigest())
        np.testing.assert_equal(np.frombuffer(out, dtype="<f4").reshape(-1, 4), point)


def test_nuscenes_sensor_world_round_trip(tmp_path):
    raw = tmp_path / "data_raw"
    make_nuscenes(raw / "nuscenes")
    path = canonical_store_dir("nuscenes", tmp_path)
    NuScenesAdapter(raw, path).ingest()
    with DatasetReader(path) as reader:
        (scene,) = reader.list_scenes()
        sweep, scan = reader.iter_samples(scene)
        sensor = np.array(sweep["extrinsic_t_ego"]).reshape(4, 4)
        ego = np.array(sweep["ego_pose_4x4"]).reshape(4, 4)
        point = np.array([1, 0, 0, 1])
        world = ego @ sensor @ point
        assert world == pytest.approx([8, 12, 3, 1])
        assert np.linalg.solve(ego @ sensor, world) == pytest.approx(point)
        (box,) = reader.get_annotations(scan["frame_id"])
        assert box["quaternion_xyzw"] == pytest.approx([0, 0, 0, 1])
        assert box["center_xyz"] == pytest.approx([2, 0, 0])


@pytest.mark.parametrize(
    ("table", "field", "count"),
    [
        ("frames", "ego_pose_4x4", 15),
        ("sensors", "extrinsic_t_ego", 12),
        ("sensors", "intrinsic_k", 8),
        ("annotations", "quaternion_xyzw", 3),
    ],
)
def test_invalid_geometry_shape(store, table, field, count):
    rows = read(store, table)
    rows[0][field] = [1.0] * count
    write_rows(store, table, rows)
    with pytest.raises(ValueError, match=field):
        DatasetReader(store)


# C. Mốc tham chiếu không được che mất độ lệch thật của từng cảm biến.
def test_zero_clock_and_tied_samples(store):
    with DatasetReader(store) as reader:
        (scene,) = reader.list_scenes()
        a, b, c = reader.iter_samples(scene)
        assert a["timestamp_ns"] == a["frame_timestamp_ns"] == 0
        assert b["timestamp_ns"] == c["timestamp_ns"] == 100000001
        assert [b["stream_id"], c["stream_id"]] == ["oxts", "velodyne_points"]
        assert a["clock_id"] == scene


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timestamp_ns", 60000000),
        ("clock_id", "other-clock"),
        ("ego_pose_4x4", np.eye(4).ravel().tolist()),
    ],
)
def test_capture_metadata_independent_of_frame(store, field, value):
    samples = read(store, "sensor_samples")
    samples[0][field] = value
    write_rows(store, "sensor_samples", samples)
    with DatasetReader(store) as reader:
        sample = next(
            s
            for s in reader.iter_samples(samples[0]["scene_id"])
            if s["sample_id"] == samples[0]["sample_id"]
        )
        assert sample[field] == value
        assert sample["frame_" + field] == read(store, "frames")[0][field]
        assert sample["frame_" + field] != value


def test_frame_gaps_and_backsteps_are_visible(store):
    frames = read(store, "frames")
    frames[0]["timestamp_ns"] = 200000000
    frames[1]["frame_index"] = 3
    write_rows(store, "frames", frames[::-1])
    with DatasetReader(store) as reader:
        first, last = reader.iter_frames(frames[0]["scene_id"])
        assert last["frame_index"] - first["frame_index"] == 3
        assert first["timestamp_ns"] > last["timestamp_ns"]


def test_two_camera_captures_per_scan(store):
    samples = read(store, "sensor_samples")
    scan = samples[-1]
    cameras = [
        dict(
            scan,
            stream_id="cam",
            sensor_id="camera",
            calibration_id=None,
            sample_id=str(i),
            timestamp_ns=scan["timestamp_ns"] + i * 50000000,
        )
        for i in range(2)
    ]
    write_rows(store, "sensor_samples", [*samples, *cameras])
    with DatasetReader(store) as reader:
        (scene,) = reader.list_scenes()
        result = list(reader.iter_samples(scene, streams=["cam", "velodyne_points"]))
        assert [r["stream_id"] for r in result] == ["cam", "velodyne_points", "cam"]
        assert len({r["frame_id"] for r in result}) == 1
        assert result[-1]["timestamp_ns"] - result[1]["timestamp_ns"] == 50000000


# D. SHA-256 bảo vệ byte lưu trữ, codec mới quyết định cách giải mã.
@pytest.mark.parametrize("color", [0, 255, 131])
def test_odd_jpeg_round_trip(tmp_path, color):
    pixels = np.full((17, 31, 3), color, np.uint8)
    ok, encoded = cv2.imencode(".jpg", pixels)
    assert ok
    path = tmp_path / "camera.jpg"
    path.write_bytes(encoded.tobytes())
    with PayloadReader(blobs_root=tmp_path) as reader:
        data = reader.read({"root": "blobs", "relative_path": path.name}, sha256(encoded).hexdigest())
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_allclose(decoded, pixels, atol=1)


@pytest.mark.parametrize("damage", ["truncated", "header", "text"])
def test_damaged_derived_blob(tmp_path, damage):
    data = zstd.ZstdCompressor().compress(bytes(4096))
    broken = {"truncated": data[:-1], "header": b"????" + data[4:], "text": b"text"}[damage]
    (tmp_path / "scan.zst").write_bytes(broken)
    with PayloadReader(blobs_root=tmp_path) as reader, pytest.raises(ValueError, match="SHA-256"):
        reader.read({"root": "blobs", "relative_path": "scan.zst"}, sha256(data).hexdigest())


def test_large_tar_members_out_of_order(tmp_path):
    raw = tmp_path / "scan.bin"
    raw.write_bytes(bytes(range(256)) * 65537)
    digest = sha256(raw.read_bytes()).hexdigest()
    with tarfile.open(tmp_path / "sweeps.tgz", "w:gz") as archive:
        archive.add(raw, arcname="last.bin")
        raw.write_bytes(b"first")
        archive.add(raw, arcname="first.bin")
    refs = [
        {"root": "raw", "relative_path": "sweeps.tgz", "archive_member": name}
        for name in ["first.bin", "last.bin"]
    ]
    with PayloadReader(tmp_path) as reader:
        reader.prepare(refs)
        assert reader.read(refs[0], sha256(b"first").hexdigest()) == b"first"
        assert len(reader.read(refs[1], digest)) == 256 * 65537


# E. Đường dẫn trong metadata phải nằm trong thư mục đã cấu hình.
@pytest.mark.parametrize("archive", [None, "zip", "tgz"])
def test_missing_member_or_file(tmp_path, archive):
    ref = {"root": "raw", "relative_path": "missing"}
    if archive:
        ref.update(relative_path="test." + archive, archive_member="missing")
        with (
            ZipFile(tmp_path / "test.zip", "w")
            if archive == "zip"
            else tarfile.open(tmp_path / "test.tgz", "w:gz")
        ):
            pass
    with PayloadReader(tmp_path) as reader, pytest.raises(FileNotFoundError):
        reader.read(ref, sha256(b"").hexdigest())


def test_symlink_escape(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (tmp_path / "outside").write_bytes(b"test")
    (raw / "link").symlink_to(tmp_path / "outside")
    with PayloadReader(raw) as reader, pytest.raises(ValueError):
        reader.read({"root": "raw", "relative_path": "link"}, sha256(b"test").hexdigest())


def test_record_is_not_entire_file(tmp_path):
    with PayloadReader(tmp_path) as reader, pytest.raises(NotImplementedError):
        reader.read({"root": "raw", "relative_path": "data.tfrecord", "record_index": 0}, "")


def test_multiple_components_and_derived_links(store):
    blobs = read(store, "blobs")
    scan = next(b for b in blobs if b["encoding"] == "kitti_f32x4")
    second = dict(scan, component_key="return_2", blob_id="second")
    derived = dict(second, blob_id="second:zstd", derived_from_blob_id="second")
    write_rows(store, "blobs", [*blobs, second, derived])
    with DatasetReader(store) as reader:
        (scene,) = reader.list_scenes()
        rows = list(reader.iter_samples(scene, streams="velodyne_points", version="all"))
        assert [r["blob_id"] for r in rows] == [scan["blob_id"], "second", "second:zstd"]
    # Hai return thuộc cùng một sample nhưng không thể dùng chung blob cha.
    derived["derived_from_blob_id"] = scan["blob_id"]
    write_rows(store, "blobs", [*blobs, second, derived])
    with pytest.raises(ValueError, match="Invalid reference in blobs"):
        DatasetReader(store)


def test_no_payload_on_empty_selection(store):
    with DatasetReader(store) as reader:
        (scene,) = reader.list_scenes()
        assert not list(reader.iter_payloads(scene, streams=[]))
        assert not list(reader.iter_samples(scene, streams="not-in-scene"))
        with pytest.raises(ValueError, match="version|original"):
            reader.iter_samples(scene, version="unknown")


def test_table_symlink_cannot_escape_store(store, tmp_path):
    path = store / "frames.parquet"
    target = path.rename(tmp_path / "outside.parquet")
    path.symlink_to(target)
    with pytest.raises(ValueError, match="ngoài vùng"):
        DatasetReader(store)
