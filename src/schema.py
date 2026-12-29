"""Hợp đồng Parquet v0.1 và khởi tạo kho chuẩn hóa cho các dataset P0."""

import re
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from src.utils.security import safe_resolve_path

SCHEMA_VERSION = "0.1"
P0_DATASETS = ("kitti", "nuscenes")
SCHEMA_METADATA = {
    b"schema_version": SCHEMA_VERSION.encode(),
    b"ego_frame": b"REP-103 base_link (+X forward, +Y left, +Z up)",
    b"length_unit": b"m",
    b"timestamp_unit": b"ns",
    b"transform_convention": b"row-major T_target_from_source",
    b"quaternion_order": b"xyzw",
}

# Parquet lists remain interoperable when optional rows contain nulls. Shapes
# (3, 4, 9, 12, or 16 values) are part of the geometry contract.
GEOMETRY = pa.list_(pa.field("element", pa.float64(), nullable=False))
STORAGE_REF = pa.struct([
    pa.field("root", pa.string(), nullable=False),
    pa.field("relative_path", pa.string(), nullable=False),
    pa.field("archive_member", pa.string()),
    pa.field("record_index", pa.int64()),
])

FRAMES_SCHEMA = pa.schema([
    pa.field("frame_id", pa.string(), nullable=False),
    pa.field("dataset", pa.string(), nullable=False),
    pa.field("source_version", pa.string(), nullable=False),
    pa.field("scene_id", pa.string(), nullable=False),
    pa.field("frame_index", pa.int64(), nullable=False),
    pa.field("timestamp_ns", pa.int64(), nullable=False),
    pa.field("clock_id", pa.string(), nullable=False),
    pa.field("ego_pose_4x4", GEOMETRY),
    pa.field("world_frame_id", pa.string()),
    pa.field("source_frame_id", pa.string(), nullable=False),
    pa.field("source_timestamp", pa.string()),
], metadata=SCHEMA_METADATA)

SENSORS_SCHEMA = pa.schema([
    pa.field("calibration_id", pa.string(), nullable=False),
    pa.field("sensor_id", pa.string(), nullable=False),
    pa.field("modality", pa.string(), nullable=False),
    pa.field("sensor_frame", pa.string(), nullable=False),
    pa.field("extrinsic_t_ego", GEOMETRY),
    pa.field("intrinsic_k", GEOMETRY),
    pa.field("width", pa.int32()),
    pa.field("height", pa.int32()),
    pa.field("image_state", pa.string()),
    pa.field("camera_model", pa.string()),
    pa.field("distortion_model", pa.string()),
    pa.field("distortion_coeffs", GEOMETRY),
    pa.field("rectification_r", GEOMETRY),
    pa.field("projection_p", GEOMETRY),
], metadata=SCHEMA_METADATA)

SENSOR_SAMPLES_SCHEMA = pa.schema([
    pa.field("sample_id", pa.string(), nullable=False),
    pa.field("scene_id", pa.string(), nullable=False),
    pa.field("sensor_id", pa.string(), nullable=False),
    pa.field("stream_id", pa.string(), nullable=False),
    pa.field("calibration_id", pa.string()),
    pa.field("frame_id", pa.string()),
    pa.field("timestamp_ns", pa.int64(), nullable=False),
    pa.field("clock_id", pa.string(), nullable=False),
    pa.field("timestamp_kind", pa.string(), nullable=False),
    pa.field("start_ns", pa.int64()),
    pa.field("end_ns", pa.int64()),
    pa.field("ego_pose_4x4", GEOMETRY),
    pa.field("world_frame_id", pa.string()),
    pa.field("source_sample_id", pa.string(), nullable=False),
    pa.field("source_ego_pose_id", pa.string()),
    pa.field("source_timestamp", pa.string()),
    pa.field("is_key_frame", pa.bool_()),
], metadata=SCHEMA_METADATA)

BLOBS_SCHEMA = pa.schema([
    pa.field("blob_id", pa.string(), nullable=False),
    pa.field("sample_id", pa.string(), nullable=False),
    pa.field("component_key", pa.string(), nullable=False),
    pa.field("encoding", pa.string(), nullable=False),
    pa.field("codec", pa.string()),
    pa.field("codec_params", pa.string()),
    pa.field("storage_ref", STORAGE_REF, nullable=False),
    pa.field("sha256", pa.string(), nullable=False),
    pa.field("payload_schema_id", pa.string()),
    pa.field("derived_from_blob_id", pa.string()),
    pa.field("raw_bytes", pa.int64()),
    pa.field("comp_bytes", pa.int64()),
], metadata=SCHEMA_METADATA)

ANNOTATIONS_SCHEMA = pa.schema([
    pa.field("annotation_id", pa.string(), nullable=False),
    pa.field("annotation_type", pa.string(), nullable=False),
    pa.field("frame_id", pa.string()),
    pa.field("sample_id", pa.string()),
    pa.field("track_id", pa.string()),
    pa.field("class_name", pa.string()),
    pa.field("source_class", pa.string()),
    pa.field("coordinate_frame", pa.string()),
    pa.field("center_xyz", GEOMETRY),
    pa.field("size_lwh", GEOMETRY),
    pa.field("quaternion_xyzw", GEOMETRY),
    pa.field("bbox_2d_xyxy", GEOMETRY),
    pa.field("mask_ref", STORAGE_REF),
    pa.field("num_points", pa.int32()),
    pa.field("source_annotation_id", pa.string()),
    pa.field("source_fields", pa.string()),
], metadata=SCHEMA_METADATA)

QA_REPORTS_SCHEMA = pa.schema([
    pa.field("qa_result_id", pa.string(), nullable=False),
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("rule_id", pa.string(), nullable=False),
    pa.field("stage", pa.string(), nullable=False),
    pa.field("severity", pa.string(), nullable=False),
    pa.field("status", pa.string(), nullable=False),
    pa.field("scene_id", pa.string()),
    pa.field("frame_id", pa.string()),
    pa.field("sample_id", pa.string()),
    pa.field("calibration_id", pa.string()),
    pa.field("blob_id", pa.string()),
    pa.field("observed", pa.float64()),
    pa.field("threshold", pa.float64()),
    pa.field("message", pa.string()),
    pa.field("evidence_ref", pa.string()),
], metadata=SCHEMA_METADATA)

TABLE_SCHEMAS = {
    "frames": FRAMES_SCHEMA,
    "sensors": SENSORS_SCHEMA,
    "sensor_samples": SENSOR_SAMPLES_SCHEMA,
    "blobs": BLOBS_SCHEMA,
    "annotations": ANNOTATIONS_SCHEMA,
    "qa_reports": QA_REPORTS_SCHEMA,
}
CORE_SCHEMAS = TABLE_SCHEMAS


def canonical_store_dir(dataset: str, project_root: Path = Path(".")) -> Path:
    """Trả về thư mục chứa trực tiếp các file Parquet của dataset."""
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", dataset):
        raise ValueError(f"Dataset P0 hoặc mở rộng không hợp lệ: {dataset!r}")
    return safe_resolve_path(project_root, f"data_unified/tables/{dataset}")


def initialize_store(store_dir: Path) -> None:
    """Tạo các bảng rỗng còn thiếu và kiểm tra schema của bảng đã có."""
    store_dir.mkdir(parents=True, exist_ok=True)
    missing = {}
    for name, schema in TABLE_SCHEMAS.items():
        path = store_dir / f"{name}.parquet"
        if path.is_file():
            if not pq.read_schema(path).equals(schema, check_metadata=True):
                raise ValueError(f"Schema không khớp v{SCHEMA_VERSION}: {path}")
        else:
            missing[path] = schema

    if missing:
        with TemporaryDirectory(dir=store_dir) as temp_dir:
            for path, schema in missing.items():
                staged = Path(temp_dir) / path.name
                pq.write_table(schema.empty_table(), staged, compression="zstd")
                try:
                    # Publish a complete file without overwriting another writer.
                    path.hardlink_to(staged)
                except FileExistsError:
                    if not pq.read_schema(path).equals(schema, check_metadata=True):
                        raise ValueError(f"Schema không khớp v{SCHEMA_VERSION}: {path}") from None


def main() -> None:
    parser = ArgumentParser(description="Khởi tạo sáu bảng Parquet rỗng theo schema v0.1.")
    parser.add_argument("--dataset", required=True, help="Tên dataset, ví dụ kitti hoặc nuscenes")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    try:
        store_dir = canonical_store_dir(args.dataset, args.project_root)
    except ValueError as error:
        parser.error(str(error))
    initialize_store(store_dir)
    print(store_dir)


if __name__ == "__main__":
    main()
