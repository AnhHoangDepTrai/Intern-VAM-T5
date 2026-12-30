"""Xuất dữ liệu 6 bảng Parquet + Blob thành file .mcap để xem trên Lichtblick / Foxglove."""

from __future__ import annotations

import base64
import json
import sys
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from mcap.writer import CompressionType, Writer

from src.qa.validator import _resolve_blob_path

# NumericType.FLOAT32 trong Foxglove PackedElementField = 7
FOXGLOVE_FLOAT32 = 7
# SceneEntityDeletionType.ALL trong Foxglove SceneUpdate = 1
FOXGLOVE_DELETE_ALL = 1

LIDAR_FIELDS: dict[str, list[tuple[str, int]]] = {
    "kitti_f32x4": [("x", 0), ("y", 4), ("z", 8), ("intensity", 12)],
    "nuscenes_f32x5": [("x", 0), ("y", 4), ("z", 8), ("intensity", 12), ("ring", 16)],
}

CAMERA_FORMATS: dict[str, str] = {
    "png": "png",
    "jpeg": "jpeg",
    "jpg": "jpeg",
    "webp": "webp",
}

_TIME_SCHEMA = {
    "type": "object",
    "properties": {
        "sec": {"type": "integer"},
        "nsec": {"type": "integer"},
    },
    "required": ["sec", "nsec"],
}

_VEC3_SCHEMA = {
    "type": "object",
    "properties": {
        "x": {"type": "number"},
        "y": {"type": "number"},
        "z": {"type": "number"},
    },
    "required": ["x", "y", "z"],
}

_QUAT_SCHEMA = {
    "type": "object",
    "properties": {
        "x": {"type": "number"},
        "y": {"type": "number"},
        "z": {"type": "number"},
        "w": {"type": "number"},
    },
    "required": ["x", "y", "z", "w"],
}

_POSE_SCHEMA = {
    "type": "object",
    "properties": {
        "position": _VEC3_SCHEMA,
        "orientation": _QUAT_SCHEMA,
    },
    "required": ["position", "orientation"],
}

FOXGLOVE_JSON_SCHEMAS: dict[str, dict[str, Any]] = {
    "foxglove.FrameTransform": {
        "title": "foxglove.FrameTransform",
        "type": "object",
        "properties": {
            "timestamp": _TIME_SCHEMA,
            "parent_frame_id": {"type": "string"},
            "child_frame_id": {"type": "string"},
            "translation": _VEC3_SCHEMA,
            "rotation": _QUAT_SCHEMA,
        },
        "required": ["timestamp", "parent_frame_id", "child_frame_id", "translation", "rotation"],
    },
    "foxglove.CompressedImage": {
        "title": "foxglove.CompressedImage",
        "type": "object",
        "properties": {
            "timestamp": _TIME_SCHEMA,
            "frame_id": {"type": "string"},
            "data": {"type": "string", "contentEncoding": "base64"},
            "format": {"type": "string"},
        },
        "required": ["timestamp", "frame_id", "data", "format"],
    },
    "foxglove.PointCloud": {
        "title": "foxglove.PointCloud",
        "type": "object",
        "properties": {
            "timestamp": _TIME_SCHEMA,
            "frame_id": {"type": "string"},
            "pose": _POSE_SCHEMA,
            "point_stride": {"type": "integer"},
            "fields": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "offset": {"type": "integer"},
                        "type": {"type": "integer"},
                    },
                    "required": ["name", "offset", "type"],
                },
            },
            "data": {"type": "string", "contentEncoding": "base64"},
        },
        "required": ["timestamp", "frame_id", "pose", "point_stride", "fields", "data"],
    },
    "foxglove.SceneUpdate": {
        "title": "foxglove.SceneUpdate",
        "type": "object",
        "properties": {
            "deletions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "timestamp": _TIME_SCHEMA,
                        "type": {"type": "integer"},
                        "id": {"type": "string"},
                    },
                    "required": ["timestamp", "type", "id"],
                },
            },
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "timestamp": _TIME_SCHEMA,
                        "frame_id": {"type": "string"},
                        "id": {"type": "string"},
                        "lifetime": _TIME_SCHEMA,
                        "frame_locked": {"type": "boolean"},
                        "metadata": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "key": {"type": "string"},
                                    "value": {"type": "string"},
                                },
                                "required": ["key", "value"],
                            },
                        },
                        "cubes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "pose": _POSE_SCHEMA,
                                    "size": _VEC3_SCHEMA,
                                    "color": {
                                        "type": "object",
                                        "properties": {
                                            "r": {"type": "number"},
                                            "g": {"type": "number"},
                                            "b": {"type": "number"},
                                            "a": {"type": "number"},
                                        },
                                        "required": ["r", "g", "b", "a"],
                                    },
                                },
                                "required": ["pose", "size", "color"],
                            },
                        },
                    },
                    "required": ["timestamp", "frame_id", "id", "lifetime", "frame_locked", "cubes"],
                },
            },
        },
        "required": ["deletions", "entities"],
    },
}


def _ns_to_time(timestamp_ns: int) -> dict[str, int]:
    sec, nsec = divmod(int(timestamp_ns), 1_000_000_000)
    return {"sec": sec, "nsec": nsec}


def rot_matrix_to_quat_xyzw(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Chuyển ma trận quay 3x3 sang quaternion chuẩn hóa (x, y, z, w) ổn định số học."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 1e-12))
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 1e-12))
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 1e-12))
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s

    q = np.array([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    q /= norm
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _mat16_to_tf(
    mat_16: list[float],
    *,
    timestamp_ns: int,
    parent_frame_id: str,
    child_frame_id: str,
) -> dict[str, Any]:
    m = np.asarray(mat_16, dtype=np.float64).reshape(4, 4)
    qx, qy, qz, qw = rot_matrix_to_quat_xyzw(m[:3, :3])
    return {
        "timestamp": _ns_to_time(timestamp_ns),
        "parent_frame_id": parent_frame_id,
        "child_frame_id": child_frame_id,
        "translation": {"x": float(m[0, 3]), "y": float(m[1, 3]), "z": float(m[2, 3])},
        "rotation": {"x": qx, "y": qy, "z": qz, "w": qw},
    }


def _box_color(class_name: str | None) -> dict[str, float]:
    label = (class_name or "").lower()
    if any(k in label for k in ("pedestrian", "human", "person")):
        return {"r": 1.0, "g": 0.35, "b": 0.2, "a": 0.45}
    if any(k in label for k in ("cyclist", "bicycle", "motorcycle", "bike")):
        return {"r": 0.2, "g": 0.85, "b": 0.35, "a": 0.45}
    if any(k in label for k in ("truck", "bus", "tram", "trailer", "van")):
        return {"r": 1.0, "g": 0.8, "b": 0.15, "a": 0.45}
    return {"r": 0.15, "g": 0.75, "b": 1.0, "a": 0.45}


def _sanitize_topic_segment(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "_-") else "_" for c in name)


def export_mcap(
    store_dir: Path,
    out_path: Path,
    *,
    scene_id: str | None = None,
    raw_root: Path | None = Path("data_raw"),
    blobs_root: Path | None = None,
    keyframes_only: bool = True,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Xuất một cảnh từ kho 6 bảng Parquet sang file .mcap chuẩn Foxglove JSON Schema."""
    store_dir = Path(store_dir).resolve()
    out_path = Path(out_path).resolve()
    raw_root_resolved = Path(raw_root).resolve() if raw_root is not None else None
    blobs_root_resolved = Path(blobs_root).resolve() if blobs_root is not None else None

    frames_all = pq.read_table(store_dir / "frames.parquet").to_pylist()
    if not frames_all:
        raise ValueError(f"Bảng frames.parquet rỗng trong {store_dir}")

    available_scenes = sorted({r["scene_id"] for r in frames_all})
    selected_scene = scene_id or available_scenes[0]
    if selected_scene not in available_scenes:
        raise ValueError(f"Không tìm thấy scene_id={selected_scene!r}. Hiện có: {available_scenes}")

    frames = sorted(
        (r for r in frames_all if r["scene_id"] == selected_scene),
        key=lambda r: (r["timestamp_ns"], r["frame_index"]),
    )
    if max_frames is not None and max_frames > 0:
        frames = frames[:max_frames]
    frame_ids = {r["frame_id"] for r in frames}
    frame_by_id = {r["frame_id"]: r for r in frames}

    sensors_by_cal = {
        r["calibration_id"]: r for r in pq.read_table(store_dir / "sensors.parquet").to_pylist()
    }

    samples_all = pq.read_table(store_dir / "sensor_samples.parquet").to_pylist()
    samples = [
        r
        for r in samples_all
        if r["scene_id"] == selected_scene
        and (r["frame_id"] is None or r["frame_id"] in frame_ids)
        and (not keyframes_only or r["is_key_frame"] is not False)
    ]
    sample_by_id = {r["sample_id"]: r for r in samples}

    # Ưu tiên blob gốc (derived_from_blob_id is None) cho MVP pre-compression.
    blobs_by_sample: dict[str, dict[str, Any]] = {}
    for row in pq.read_table(store_dir / "blobs.parquet").to_pylist():
        sid = row["sample_id"]
        if sid not in sample_by_id:
            continue
        if row["derived_from_blob_id"] is None or sid not in blobs_by_sample:
            blobs_by_sample[sid] = row

    anns_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pq.read_table(store_dir / "annotations.parquet").to_pylist():
        if row["annotation_type"] != "box_3d":
            continue
        fid = row["frame_id"]
        if fid in frame_by_id:
            anns_by_frame[fid].append(row)

    # Thu thập danh sách sự kiện nhẹ rồi sắp theo timestamp tăng dần để MCAP seek mượt.
    # priority: 0=TF, 1=LiDAR, 2=Camera, 3=Boxes
    events: list[tuple[int, int, str, Any]] = []

    used_cals = {
        s["calibration_id"]
        for s in samples
        if s["calibration_id"] in sensors_by_cal
    }
    for frame in frames:
        ts_ns = int(frame["timestamp_ns"])
        if frame["ego_pose_4x4"] is not None:
            events.append(
                (
                    ts_ns,
                    0,
                    "tf",
                    _mat16_to_tf(
                        frame["ego_pose_4x4"],
                        timestamp_ns=ts_ns,
                        parent_frame_id=frame["world_frame_id"] or "world",
                        child_frame_id="base_link",
                    ),
                )
            )
        for cal_id in sorted(used_cals):
            sensor = sensors_by_cal[cal_id]
            ext = sensor["extrinsic_t_ego"]
            if ext is None or sensor["sensor_frame"] == "base_link":
                continue
            events.append(
                (
                    ts_ns,
                    0,
                    "tf",
                    _mat16_to_tf(
                        ext,
                        timestamp_ns=ts_ns,
                        parent_frame_id="base_link",
                        child_frame_id=sensor["sensor_frame"],
                    ),
                )
            )
        if anns_by_frame:
            events.append((ts_ns, 3, "boxes", (frame["frame_id"], ts_ns)))

    for sample in samples:
        blob_row = blobs_by_sample.get(sample["sample_id"])
        if blob_row is None:
            continue
        enc = blob_row["encoding"]
        sensor = sensors_by_cal.get(sample["calibration_id"])
        sensor_frame = sensor["sensor_frame"] if sensor else sample["stream_id"]
        ts_ns = int(sample["timestamp_ns"])
        if enc in LIDAR_FIELDS:
            events.append((ts_ns, 1, "lidar", (sample["stream_id"], sensor_frame, blob_row, ts_ns)))
        elif enc in CAMERA_FORMATS:
            events.append((ts_ns, 2, "camera", (sample["stream_id"], sensor_frame, blob_row, ts_ns)))

    events.sort(key=lambda item: (item[0], item[1]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = defaultdict(int)
    skipped_blobs = 0

    with out_path.open("wb") as stream:
        writer = Writer(stream, compression=CompressionType.ZSTD)
        writer.start(profile="foxglove", library="av-data-foundation")

        schema_ids: dict[str, int] = {}
        for schema_name, schema_obj in FOXGLOVE_JSON_SCHEMAS.items():
            schema_ids[schema_name] = writer.register_schema(
                name=schema_name,
                encoding="jsonschema",
                data=json.dumps(schema_obj, separators=(",", ":")).encode("utf-8"),
            )

        channel_ids: dict[str, int] = {}

        def _get_channel(topic: str, schema_name: str) -> int:
            if topic not in channel_ids:
                channel_ids[topic] = writer.register_channel(
                    schema_id=schema_ids[schema_name],
                    topic=topic,
                    message_encoding="json",
                )
            return channel_ids[topic]

        identity_pose = {
            "position": {"x": 0.0, "y": 0.0, "z": 0.0},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        }

        for log_time, _, kind, payload in events:
            if kind == "tf":
                ch = _get_channel("/tf", "foxglove.FrameTransform")
                writer.add_message(
                    channel_id=ch,
                    log_time=log_time,
                    publish_time=log_time,
                    data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
                )
                counts["/tf"] += 1

            elif kind == "lidar":
                stream_id, sensor_frame, blob_row, ts_ns = payload
                resolved, err = _resolve_blob_path(
                    blob_row["storage_ref"], raw_root=raw_root_resolved, blobs_root=blobs_root_resolved
                )
                if err is not None or resolved is None or not resolved.is_file():
                    skipped_blobs += 1
                    continue
                raw_bytes = resolved.read_bytes()
                field_specs = LIDAR_FIELDS[blob_row["encoding"]]
                stride = len(field_specs) * 4
                if not raw_bytes or len(raw_bytes) % stride != 0:
                    skipped_blobs += 1
                    continue
                topic = f"/lidar/{_sanitize_topic_segment(stream_id)}"
                msg = {
                    "timestamp": _ns_to_time(ts_ns),
                    "frame_id": sensor_frame,
                    "pose": identity_pose,
                    "point_stride": stride,
                    "fields": [
                        {"name": name, "offset": offset, "type": FOXGLOVE_FLOAT32}
                        for name, offset in field_specs
                    ],
                    "data": base64.b64encode(raw_bytes).decode("ascii"),
                }
                ch = _get_channel(topic, "foxglove.PointCloud")
                writer.add_message(
                    channel_id=ch,
                    log_time=log_time,
                    publish_time=log_time,
                    data=json.dumps(msg, separators=(",", ":")).encode("utf-8"),
                )
                counts[topic] += 1

            elif kind == "camera":
                stream_id, sensor_frame, blob_row, ts_ns = payload
                resolved, err = _resolve_blob_path(
                    blob_row["storage_ref"], raw_root=raw_root_resolved, blobs_root=blobs_root_resolved
                )
                if err is not None or resolved is None or not resolved.is_file():
                    skipped_blobs += 1
                    continue
                raw_bytes = resolved.read_bytes()
                topic = f"/camera/{_sanitize_topic_segment(stream_id)}"
                msg = {
                    "timestamp": _ns_to_time(ts_ns),
                    "frame_id": sensor_frame,
                    "data": base64.b64encode(raw_bytes).decode("ascii"),
                    "format": CAMERA_FORMATS[blob_row["encoding"]],
                }
                ch = _get_channel(topic, "foxglove.CompressedImage")
                writer.add_message(
                    channel_id=ch,
                    log_time=log_time,
                    publish_time=log_time,
                    data=json.dumps(msg, separators=(",", ":")).encode("utf-8"),
                )
                counts[topic] += 1

            elif kind == "boxes":
                fid, ts_ns = payload
                t_obj = _ns_to_time(ts_ns)
                entities = []
                for ann in anns_by_frame.get(fid, []):
                    center = ann["center_xyz"]
                    dims = ann["size_lwh"]
                    quat = ann["quaternion_xyzw"]
                    if not (center and dims and quat and len(center) == 3 and len(dims) == 3 and len(quat) == 4):
                        continue
                    entities.append(
                        {
                            "timestamp": t_obj,
                            "frame_id": ann["coordinate_frame"] or "base_link",
                            "id": ann["annotation_id"],
                            "lifetime": {"sec": 0, "nsec": 0},
                            "frame_locked": True,
                            "metadata": [
                                {"key": "class_name", "value": str(ann["class_name"] or "")},
                                {"key": "track_id", "value": str(ann["track_id"] or "")},
                            ],
                            "cubes": [
                                {
                                    "pose": {
                                        "position": {
                                            "x": float(center[0]),
                                            "y": float(center[1]),
                                            "z": float(center[2]),
                                        },
                                        "orientation": {
                                            "x": float(quat[0]),
                                            "y": float(quat[1]),
                                            "z": float(quat[2]),
                                            "w": float(quat[3]),
                                        },
                                    },
                                    "size": {
                                        "x": float(dims[0]),
                                        "y": float(dims[1]),
                                        "z": float(dims[2]),
                                    },
                                    "color": _box_color(ann["class_name"]),
                                }
                            ],
                        }
                    )
                msg = {
                    "deletions": [{"timestamp": t_obj, "type": FOXGLOVE_DELETE_ALL, "id": ""}],
                    "entities": entities,
                }
                ch = _get_channel("/annotations/boxes3d", "foxglove.SceneUpdate")
                writer.add_message(
                    channel_id=ch,
                    log_time=log_time,
                    publish_time=log_time,
                    data=json.dumps(msg, separators=(",", ":")).encode("utf-8"),
                )
                counts["/annotations/boxes3d"] += 1

        writer.finish()

    return {
        "scene_id": selected_scene,
        "frames": len(frames),
        "out_path": str(out_path),
        "file_bytes": out_path.stat().st_size,
        "topics": dict(sorted(counts.items())),
        "total_messages": sum(counts.values()),
        "skipped_blobs": skipped_blobs,
    }


def export_scene_to_mcap(scene_id: str, store_dir: Path, out_path: Path, raw_root: Path = Path("data_raw")) -> dict[str, Any]:
    """Alias giữ tương thích tên hàm cũ từ skeleton."""
    return export_mcap(store_dir, out_path, scene_id=scene_id, raw_root=raw_root)


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Xuất 1 cảnh từ 6 bảng Parquet sang file .mcap cho Lichtblick/Foxglove.")
    parser.add_argument("--store", type=Path, required=True, help="Thư mục chứa 6 bảng Parquet")
    parser.add_argument("--out", type=Path, required=True, help="Đường dẫn file .mcap đầu ra")
    parser.add_argument("--scene-id", type=str, default=None, help="Chọn scene_id cụ thể (mặc định lấy cảnh đầu)")
    parser.add_argument("--raw-root", type=Path, default=Path("data_raw"))
    parser.add_argument("--blobs-root", type=Path, default=None)
    parser.add_argument("--include-sweeps", action="store_true", help="Gồm cả sweeps (không chỉ keyframes)")
    parser.add_argument("--max-frames", type=int, default=None, help="Giới hạn số frame xuất nhanh")
    args = parser.parse_args(argv)

    summary = export_mcap(
        store_dir=args.store,
        out_path=args.out,
        scene_id=args.scene_id,
        raw_root=args.raw_root,
        blobs_root=args.blobs_root,
        keyframes_only=not args.include_sweeps,
        max_frames=args.max_frames,
    )
    mb = summary["file_bytes"] / (1024 * 1024)
    print(
        f"[OK] scene={summary['scene_id']} frames={summary['frames']} "
        f"messages={summary['total_messages']} size={mb:.2f} MB -> {args.out}"
    )
    for topic, count in summary["topics"].items():
        print(f"  {topic}: {count} msgs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
