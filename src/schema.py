"""Định nghĩa schema PyArrow thống nhất cho 6 bảng Parquet cốt lõi."""

import pyarrow as pa

# Quy ước chung:
# - Hệ tọa độ ego chuẩn: base_link right-handed (+X trước, +Y trái, +Z lên), đơn vị mét (m).
# - Chiều phép biến đổi: T_target_from_source (p_target = T * p_source).
# - Thời gian: int64 nanosecond theo miền đồng hồ ghi trong clock_id; không ép UTC giả.

FRAMES_SCHEMA = pa.schema([
    pa.field("frame_id", pa.string(), nullable=False),
    pa.field("scene_id", pa.string(), nullable=False),
    pa.field("dataset", pa.string(), nullable=False),
    pa.field("frame_index", pa.int32(), nullable=False),
    pa.field("timestamp_ns", pa.int64(), nullable=False),
    pa.field("clock_id", pa.string(), nullable=False),
    pa.field("time_reference", pa.string(), nullable=True),
    pa.field("ego_pose_4x4", pa.list_(pa.float64(), 16), nullable=True),
    pa.field("source_frame_id", pa.string(), nullable=True),
])

# Khóa chính: (sensor_id, calibration_id), vì nhiều cảm biến có thể dùng chung một calibration_id.
SENSORS_SCHEMA = pa.schema([
    pa.field("sensor_id", pa.string(), nullable=False),
    pa.field("calibration_id", pa.string(), nullable=False),
    pa.field("modality", pa.string(), nullable=False),
    pa.field("parent_frame", pa.string(), nullable=False),
    pa.field("sensor_frame", pa.string(), nullable=False),
    pa.field("extrinsic_t_ego", pa.list_(pa.float64(), 16), nullable=True),
    pa.field("camera_model", pa.string(), nullable=True),
    pa.field("intrinsic_k", pa.list_(pa.float64(), 9), nullable=True),
    pa.field("distortion_coeffs", pa.list_(pa.float64()), nullable=True),
    pa.field("image_state", pa.string(), nullable=True),
    pa.field("rectification_r", pa.list_(pa.float64(), 9), nullable=True),
    pa.field("projection_p", pa.list_(pa.float64(), 12), nullable=True),
    pa.field("width", pa.int32(), nullable=True),
    pa.field("height", pa.int32(), nullable=True),
    pa.field("fov_deg", pa.float32(), nullable=True),
])

SENSOR_SAMPLES_SCHEMA = pa.schema([
    pa.field("sample_id", pa.string(), nullable=False),
    pa.field("scene_id", pa.string(), nullable=False),
    pa.field("sensor_id", pa.string(), nullable=False),
    pa.field("stream_id", pa.string(), nullable=False),
    pa.field("calibration_id", pa.string(), nullable=True),
    pa.field("frame_id", pa.string(), nullable=True),
    pa.field("timestamp_ns", pa.int64(), nullable=False),
    pa.field("clock_id", pa.string(), nullable=False),
    pa.field("timestamp_kind", pa.string(), nullable=False),
    pa.field("start_ns", pa.int64(), nullable=True),
    pa.field("end_ns", pa.int64(), nullable=True),
    pa.field("ego_pose_4x4", pa.list_(pa.float64(), 16), nullable=True),
    pa.field("source_sample_id", pa.string(), nullable=True),
])

BLOBS_SCHEMA = pa.schema([
    pa.field("blob_id", pa.string(), nullable=False),
    pa.field("sample_id", pa.string(), nullable=False),
    pa.field("component_key", pa.string(), nullable=False),
    pa.field("encoding", pa.string(), nullable=False),
    pa.field("codec", pa.string(), nullable=False),
    pa.field("codec_params", pa.string(), nullable=True),
    pa.field("dtype", pa.string(), nullable=True),
    pa.field("shape", pa.list_(pa.int64()), nullable=True),
    pa.field("raw_bytes", pa.int64(), nullable=True),
    pa.field("comp_bytes", pa.int64(), nullable=True),
    pa.field("storage_ref", pa.string(), nullable=False),
    pa.field("sha256", pa.string(), nullable=False),
    pa.field("payload_schema_id", pa.string(), nullable=True),
    pa.field("derived_from_blob_id", pa.string(), nullable=True),
])

ANNOTATIONS_SCHEMA = pa.schema([
    pa.field("annotation_id", pa.string(), nullable=False),
    pa.field("annotation_type", pa.string(), nullable=False),
    pa.field("frame_id", pa.string(), nullable=True),
    pa.field("sample_id", pa.string(), nullable=True),
    pa.field("coordinate_frame", pa.string(), nullable=False),
    pa.field("track_id", pa.string(), nullable=True),
    pa.field("class_name", pa.string(), nullable=False),
    pa.field("center_xyz", pa.list_(pa.float32(), 3), nullable=True),
    pa.field("size_lwh", pa.list_(pa.float32(), 3), nullable=True),
    pa.field("quaternion_xyzw", pa.list_(pa.float64(), 4), nullable=True),
    pa.field("yaw", pa.float32(), nullable=True),
    pa.field("bbox_2d_xyxy", pa.list_(pa.float32(), 4), nullable=True),
    pa.field("mask_ref", pa.string(), nullable=True),
    pa.field("num_points", pa.int32(), nullable=True),
    pa.field("source_fields", pa.string(), nullable=True),
])

QA_REPORTS_SCHEMA = pa.schema([
    pa.field("qa_result_id", pa.string(), nullable=False),
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("rule_id", pa.string(), nullable=False),
    pa.field("stage", pa.string(), nullable=False),
    pa.field("severity", pa.string(), nullable=False),
    pa.field("status", pa.string(), nullable=False),
    pa.field("target_table", pa.string(), nullable=True),
    pa.field("target_id", pa.string(), nullable=True),
    pa.field("frame_id", pa.string(), nullable=True),
    pa.field("sensor_id", pa.string(), nullable=True),
    pa.field("sample_id", pa.string(), nullable=True),
    pa.field("observed", pa.string(), nullable=True),
    pa.field("threshold", pa.string(), nullable=True),
    pa.field("message", pa.string(), nullable=False),
    pa.field("evidence_ref", pa.string(), nullable=True),
])

CORE_SCHEMAS: dict[str, pa.Schema] = {
    "frames": FRAMES_SCHEMA,
    "sensors": SENSORS_SCHEMA,
    "sensor_samples": SENSOR_SAMPLES_SCHEMA,
    "blobs": BLOBS_SCHEMA,
    "annotations": ANNOTATIONS_SCHEMA,
    "qa_reports": QA_REPORTS_SCHEMA,
}
