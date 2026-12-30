"""Unit tests độc lập cho QA Engine (chạy trên mock 6 bảng trong tmp_path)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.qa.validator import main as qa_main
from src.qa.validator import validate
from src.schema import QA_REPORTS_SCHEMA, TABLE_SCHEMAS
from src.utils.security import sha256_file

IDENTITY_4X4 = np.eye(4, dtype=np.float64).ravel().tolist()
PINHOLE_K = [721.5, 0.0, 609.5, 0.0, 721.5, 172.8, 0.0, 0.0, 1.0]


def _write_table(store_dir: Path, name: str, rows: list[dict]) -> None:
    schema = TABLE_SCHEMAS[name]
    table = pa.Table.from_pylist(rows, schema=schema) if rows else schema.empty_table()
    pq.write_table(table, store_dir / f"{name}.parquet", compression="zstd", compression_level=1)


def _build_valid_store(tmp_path: Path) -> tuple[Path, Path]:
    """Tạo kho 6 bảng Parquet hợp lệ + 2 file raw thật (LiDAR & PNG) trong tmp_path."""
    raw_root = tmp_path / "data_raw"
    lidar_file = raw_root / "kitti" / "scene_01" / "000000.bin"
    lidar_file.parent.mkdir(parents=True, exist_ok=True)
    pts = np.array([[1.0, 2.0, 0.5, 0.8], [3.0, -1.0, 0.2, 0.4]], dtype=np.float32)
    lidar_file.write_bytes(pts.tobytes())

    cam_file = raw_root / "kitti" / "scene_01" / "000000.png"
    cam_file.write_bytes(b"\x89PNG\r\n\x1a\nfake-png-bytes")

    store_dir = tmp_path / "store"
    store_dir.mkdir(parents=True, exist_ok=True)

    _write_table(
        store_dir,
        "frames",
        [
            {
                "frame_id": "kitti:s1:0000",
                "dataset": "kitti",
                "source_version": "raw_2011_09_26",
                "scene_id": "s1",
                "frame_index": 0,
                "timestamp_ns": 1_700_000_000_000_000_000,
                "clock_id": "kitti_sync",
                "ego_pose_4x4": IDENTITY_4X4,
                "world_frame_id": "world",
                "source_frame_id": "000000",
                "source_timestamp": "2011-09-26 13:02:25.000",
            },
            {
                "frame_id": "kitti:s1:0001",
                "dataset": "kitti",
                "source_version": "raw_2011_09_26",
                "scene_id": "s1",
                "frame_index": 1,
                "timestamp_ns": 1_700_000_000_100_000_000,
                "clock_id": "kitti_sync",
                "ego_pose_4x4": IDENTITY_4X4,
                "world_frame_id": "world",
                "source_frame_id": "000001",
                "source_timestamp": "2011-09-26 13:02:25.100",
            },
        ],
    )
    _write_table(
        store_dir,
        "sensors",
        [
            {
                "calibration_id": "cal_cam0",
                "sensor_id": "cam_0",
                "modality": "camera",
                "sensor_frame": "cam_0_optical",
                "extrinsic_t_ego": IDENTITY_4X4,
                "intrinsic_k": PINHOLE_K,
                "width": 1242,
                "height": 375,
                "image_state": "rectified",
                "camera_model": "pinhole",
                "distortion_model": None,
                "distortion_coeffs": None,
                "rectification_r": None,
                "projection_p": None,
            },
            {
                "calibration_id": "cal_lidar",
                "sensor_id": "lidar_top",
                "modality": "lidar",
                "sensor_frame": "velodyne",
                "extrinsic_t_ego": IDENTITY_4X4,
                "intrinsic_k": None,
                "width": None,
                "height": None,
                "image_state": None,
                "camera_model": None,
                "distortion_model": None,
                "distortion_coeffs": None,
                "rectification_r": None,
                "projection_p": None,
            },
        ],
    )
    _write_table(
        store_dir,
        "sensor_samples",
        [
            {
                "sample_id": "s1:cam:0",
                "scene_id": "s1",
                "sensor_id": "cam_0",
                "stream_id": "cam_0",
                "calibration_id": "cal_cam0",
                "frame_id": "kitti:s1:0000",
                "timestamp_ns": 1_700_000_000_000_000_000,
                "clock_id": "kitti_sync",
                "timestamp_kind": "capture",
                "start_ns": None,
                "end_ns": None,
                "ego_pose_4x4": IDENTITY_4X4,
                "world_frame_id": "world",
                "source_sample_id": "cam_0000",
                "source_ego_pose_id": None,
                "source_timestamp": None,
                "is_key_frame": True,
            },
            {
                "sample_id": "s1:lidar:0",
                "scene_id": "s1",
                "sensor_id": "lidar_top",
                "stream_id": "lidar_top",
                "calibration_id": "cal_lidar",
                "frame_id": "kitti:s1:0000",
                "timestamp_ns": 1_700_000_000_000_000_000,  # Trùng timestamp khác stream -> hợp lệ
                "clock_id": "kitti_sync",
                "timestamp_kind": "capture",
                "start_ns": None,
                "end_ns": None,
                "ego_pose_4x4": IDENTITY_4X4,
                "world_frame_id": "world",
                "source_sample_id": "lidar_0000",
                "source_ego_pose_id": None,
                "source_timestamp": None,
                "is_key_frame": True,
            },
            {
                "sample_id": "s1:lidar:1",
                "scene_id": "s1",
                "sensor_id": "lidar_top",
                "stream_id": "lidar_top",
                "calibration_id": "cal_lidar",
                "frame_id": "kitti:s1:0001",
                "timestamp_ns": 1_700_000_000_100_000_000,
                "clock_id": "kitti_sync",
                "timestamp_kind": "capture",
                "start_ns": None,
                "end_ns": None,
                "ego_pose_4x4": IDENTITY_4X4,
                "world_frame_id": "world",
                "source_sample_id": "lidar_0001",
                "source_ego_pose_id": None,
                "source_timestamp": None,
                "is_key_frame": True,
            },
        ],
    )
    _write_table(
        store_dir,
        "blobs",
        [
            {
                "blob_id": "b:cam:0",
                "sample_id": "s1:cam:0",
                "component_key": "main",
                "encoding": "png",
                "codec": None,
                "codec_params": None,
                "storage_ref": {
                    "root": "raw",
                    "relative_path": "kitti/scene_01/000000.png",
                    "archive_member": None,
                    "record_index": None,
                },
                "sha256": sha256_file(cam_file),
                "payload_schema_id": None,
                "derived_from_blob_id": None,
                "raw_bytes": cam_file.stat().st_size,
                "comp_bytes": None,
            },
            {
                "blob_id": "b:lidar:0",
                "sample_id": "s1:lidar:0",
                "component_key": "main",
                "encoding": "kitti_f32x4",
                "codec": None,
                "codec_params": None,
                "storage_ref": {
                    "root": "raw",
                    "relative_path": "kitti/scene_01/000000.bin",
                    "archive_member": None,
                    "record_index": None,
                },
                "sha256": sha256_file(lidar_file),
                "payload_schema_id": None,
                "derived_from_blob_id": None,
                "raw_bytes": lidar_file.stat().st_size,
                "comp_bytes": None,
            },
        ],
    )
    _write_table(
        store_dir,
        "annotations",
        [
            {
                "annotation_id": "ann:0",
                "annotation_type": "box_3d",
                "frame_id": "kitti:s1:0000",
                "sample_id": None,
                "track_id": "t0",
                "class_name": "Car",
                "source_class": "Car",
                "coordinate_frame": "base_link",
                "center_xyz": [10.0, 1.0, 0.5],
                "size_lwh": [4.2, 1.8, 1.5],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "bbox_2d_xyxy": None,
                "mask_ref": None,
                "num_points": 42,
                "source_annotation_id": "0",
                "source_fields": "{}",
            }
        ],
    )
    _write_table(store_dir, "qa_reports", [])
    return store_dir, raw_root


def test_validate_clean_store_passes_and_writes_outputs(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    out_json = tmp_path / "reports" / "qa_report.json"

    report = validate(
        store_dir,
        rules_path=Path("configs/qa_rules.yaml"),
        raw_root=raw_root,
        report_path=out_json,
    )

    assert report["overall_status"] == "PASS"
    assert report["has_blocking_error"] is False
    assert report["summary"]["FAIL"] == 0
    assert report["summary"]["PASS"] == 6
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8"))["overall_status"] == "PASS"

    qa_table = pq.read_table(store_dir / "qa_reports.parquet")
    assert qa_table.schema.equals(QA_REPORTS_SCHEMA, check_metadata=True)
    assert qa_table.num_rows == 6


def test_validate_missing_table_blocks(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    (store_dir / "blobs.parquet").unlink()

    report = validate(store_dir, raw_root=raw_root)
    assert report["has_blocking_error"] is True
    assert any(f["rule_id"] == "QA_SCHEMA_001" for f in report["findings"])
    # Các rule phụ thuộc bảng blobs phải báo N/A thay vì PASS giả
    assert report["rules_summary"]["QA_BLOB_001"]["N/A"] == 1


def test_validate_wrong_schema_metadata_or_dtype_blocks(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    bad_frames = pa.table({"frame_id": ["f0"], "timestamp_ns": ["not-an-int64"]})
    pq.write_table(bad_frames, store_dir / "frames.parquet")

    report = validate(store_dir, raw_root=raw_root)
    assert report["has_blocking_error"] is True
    assert any(f["rule_id"] == "QA_SCHEMA_001" for f in report["findings"])


def test_validate_wrong_geometry_length_blocks(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    rows = pq.read_table(store_dir / "frames.parquet").to_pylist()
    rows[0]["ego_pose_4x4"] = [1.0, 0.0, 0.0]  # Sai độ dài 3 thay vì 16
    _write_table(store_dir, "frames", rows)

    report = validate(store_dir, raw_root=raw_root)
    assert report["has_blocking_error"] is True
    assert any(f["rule_id"] == "QA_SCHEMA_001" for f in report["findings"])


def test_validate_orphan_blob_and_duplicate_key_blocks(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    rows = pq.read_table(store_dir / "blobs.parquet").to_pylist()
    rows[0]["sample_id"] = "nonexistent:sample"
    rows.append(dict(rows[1]))  # Trùng blob_id
    _write_table(store_dir, "blobs", rows)

    report = validate(store_dir, raw_root=raw_root)
    assert report["has_blocking_error"] is True
    link_findings = [f for f in report["findings"] if f["rule_id"] == "QA_LINK_001"]
    assert len(link_findings) >= 2


def test_validate_cross_scene_frame_mismatch_blocks(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    rows = pq.read_table(store_dir / "sensor_samples.parquet").to_pylist()
    rows[0]["scene_id"] = "s2"
    _write_table(store_dir, "sensor_samples", rows)

    report = validate(store_dir, raw_root=raw_root)
    assert report["has_blocking_error"] is True
    assert any(f["rule_id"] == "QA_LINK_001" and "scene_id" in f["message"] for f in report["findings"])


def test_validate_backwards_timestamp_within_stream_blocks(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    rows = pq.read_table(store_dir / "sensor_samples.parquet").to_pylist()
    rows[2]["timestamp_ns"] = rows[1]["timestamp_ns"] - 50  # Nhảy lùi trong cùng stream lidar_top
    _write_table(store_dir, "sensor_samples", rows)

    report = validate(store_dir, raw_root=raw_root)
    assert report["has_blocking_error"] is True
    assert any(f["rule_id"] == "QA_TIME_001" for f in report["findings"])


def test_validate_invalid_extrinsic_and_focal_and_box3d_blocks(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    s_rows = pq.read_table(store_dir / "sensors.parquet").to_pylist()
    refl = np.eye(4)
    refl[0, 0] = -1.0
    s_rows[0]["extrinsic_t_ego"] = refl.ravel().tolist()
    s_rows[0]["intrinsic_k"] = [0.0, 0.0, 609.5, 0.0, 721.5, 172.8, 0.0, 0.0, 1.0]
    _write_table(store_dir, "sensors", s_rows)

    a_rows = pq.read_table(store_dir / "annotations.parquet").to_pylist()
    a_rows[0]["size_lwh"] = [-1.0, 1.8, 1.5]
    a_rows[0]["quaternion_xyzw"] = [0.0, 0.0, 0.0, 2.0]
    _write_table(store_dir, "annotations", a_rows)

    report = validate(store_dir, raw_root=raw_root)
    assert report["has_blocking_error"] is True
    calib_findings = [f for f in report["findings"] if f["rule_id"] == "QA_CALIB_001"]
    assert len(calib_findings) == 4


def test_validate_path_traversal_and_sha256_mismatch_blocks(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    b_rows = pq.read_table(store_dir / "blobs.parquet").to_pylist()
    b_rows[0]["storage_ref"] = {
        "root": "raw",
        "relative_path": "../../etc/passwd",
        "archive_member": None,
        "record_index": None,
    }
    b_rows[1]["sha256"] = "0" * 64
    _write_table(store_dir, "blobs", b_rows)

    report = validate(store_dir, raw_root=raw_root)
    assert report["has_blocking_error"] is True
    blob_findings = [f for f in report["findings"] if f["rule_id"] == "QA_BLOB_001"]
    assert len(blob_findings) == 2


def test_validate_lidar_nan_and_empty_blocks(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    lidar_file = raw_root / "kitti" / "scene_01" / "000000.bin"
    bad_pts = np.array([[1.0, np.nan, 0.5, 0.8]], dtype=np.float32)
    lidar_file.write_bytes(bad_pts.tobytes())

    b_rows = pq.read_table(store_dir / "blobs.parquet").to_pylist()
    b_rows[1]["sha256"] = sha256_file(lidar_file)
    b_rows[1]["raw_bytes"] = lidar_file.stat().st_size
    _write_table(store_dir, "blobs", b_rows)

    report = validate(store_dir, raw_root=raw_root)
    assert report["has_blocking_error"] is True
    assert any(f["rule_id"] == "QA_SENSOR_001" and "NaN/Inf" in f["message"] for f in report["findings"])


def test_cli_exit_codes(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    out_json = tmp_path / "qa.json"
    code_ok = qa_main(["--store", str(store_dir), "--raw-root", str(raw_root), "--out", str(out_json)])
    assert code_ok == 0

    (store_dir / "blobs.parquet").unlink()
    code_fail = qa_main(["--store", str(store_dir), "--raw-root", str(raw_root), "--out", str(out_json)])
    assert code_fail == 1
