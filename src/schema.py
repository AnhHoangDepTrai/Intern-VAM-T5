"""[TV1] Định nghĩa schema PyArrow thống nhất cho 5 bảng Parquet cốt lõi."""

import pyarrow as pa

# Quy ước chung: hệ trục base_link (+X trước, +Y trái, +Z lên), mét, UTC nanoseconds.
FRAMES_SCHEMA = pa.schema([
    ("dataset", pa.string()),
    ("scene_id", pa.string()),
    ("frame_id", pa.string()),
    ("timestamp_ns", pa.int64()),
    ("ego_pose_4x4", pa.list_(pa.float64(), 16)),
])

SENSORS_SCHEMA = pa.schema([
    ("sensor_id", pa.string()),
    ("modality", pa.string()),
    ("intrinsic_k", pa.list_(pa.float64(), 9)),
    ("extrinsic_t_ego", pa.list_(pa.float64(), 16)),
    ("width", pa.int32()),
    ("height", pa.int32()),
    ("fov_deg", pa.float32()),
])

BLOBS_SCHEMA = pa.schema([
    ("frame_id", pa.string()),
    ("sensor_id", pa.string()),
    ("timestamp_ns", pa.int64()),
    ("codec", pa.string()),
    ("raw_bytes", pa.int64()),
    ("comp_bytes", pa.int64()),
    ("rel_path", pa.string()),
    ("sha256", pa.string()),
])

ANNOTATIONS_SCHEMA = pa.schema([
    ("frame_id", pa.string()),
    ("track_id", pa.string()),
    ("class_name", pa.string()),
    ("center_xyz", pa.list_(pa.float32(), 3)),
    ("size_lwh", pa.list_(pa.float32(), 3)),
    ("yaw", pa.float32()),
    ("num_points", pa.int32()),
])

QA_REPORTS_SCHEMA = pa.schema([
    ("frame_id", pa.string()),
    ("sensor_id", pa.string()),
    ("rule_name", pa.string()),
    ("severity", pa.string()),
    ("detail", pa.string()),
])
