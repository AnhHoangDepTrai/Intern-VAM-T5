"""Kiểm định chất lượng tự động (QA) trên 6 bảng Parquet cốt lõi."""

from __future__ import annotations

import json
import os
import sys
import uuid
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.schema import QA_REPORTS_SCHEMA, SCHEMA_VERSION, TABLE_SCHEMAS
from src.utils.security import safe_resolve_path, sha256_file

DATA_TABLES = ("frames", "sensors", "sensor_samples", "blobs", "annotations")

# Quy ước độ dài vector/ma trận cho các cột GEOMETRY theo hợp đồng v0.1.
GEOMETRY_LENGTHS: dict[str, dict[str, int]] = {
    "frames": {"ego_pose_4x4": 16},
    "sensors": {
        "extrinsic_t_ego": 16,
        "intrinsic_k": 9,
        "rectification_r": 9,
        "projection_p": 12,
    },
    "sensor_samples": {"ego_pose_4x4": 16},
    "annotations": {
        "center_xyz": 3,
        "size_lwh": 3,
        "quaternion_xyzw": 4,
        "bbox_2d_xyxy": 4,
    },
}

DEFAULT_RULES: dict[str, Any] = {
    "version": "0.1.0",
    "rules": {
        "QA_SCHEMA_001": {
            "name": "core_tables_schema_and_geometry_lengths",
            "severity": "ERROR",
            "enabled": True,
            "check_metadata": True,
            "allow_empty_annotations": True,
        },
        "QA_LINK_001": {
            "name": "primary_and_foreign_key_integrity",
            "severity": "ERROR",
            "enabled": True,
        },
        "QA_TIME_001": {
            "name": "monotonic_timestamp_per_stream",
            "severity": "ERROR",
            "enabled": True,
            "strict": False,
        },
        "QA_CALIB_001": {
            "name": "valid_se3_intrinsics_and_box3d",
            "severity": "ERROR",
            "enabled": True,
            "se3_tol": 1e-3,
            "quat_tol": 1e-3,
            "min_focal": 0.0,
            "min_box_dim": 0.0,
        },
        "QA_BLOB_001": {
            "name": "safe_storage_ref_and_sha256",
            "severity": "ERROR",
            "enabled": True,
            "verify_sha256": True,
            "verify_raw_bytes": True,
        },
        "QA_SENSOR_001": {
            "name": "lidar_finite_and_non_empty",
            "severity": "ERROR",
            "enabled": True,
            "lidar_encodings": {"kitti_f32x4": 4, "nuscenes_f32x5": 5},
            "max_lidar_blobs": 0,
        },
    },
}


def check_extrinsic_matrix(mat_16: list[float], tol: float = 1e-3) -> bool:
    """Đảm bảo ma trận biến đổi thuần nhất 4x4 thuộc SE(3) hợp lệ.

    Kiểm tra đồng thời: phần quay trực giao (R^T R ≈ I), quay thuận tay phải
    (det(R) ≈ +1, loại ma trận phản xạ -1) và hàng cuối [0, 0, 0, 1].
    """
    if len(mat_16) != 16:
        return False
    m = np.asarray(mat_16, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(m)):
        return False
    rot = m[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=tol):
        return False
    if abs(float(np.linalg.det(rot)) - 1.0) > tol:
        return False
    return bool(np.allclose(m[3, :], [0.0, 0.0, 0.0, 1.0], atol=tol))


def check_monotonic_timestamps(timestamps_ns: list[int], *, strict: bool = False) -> list[int]:
    """Trả về vị trí timestamp <= 0, nhảy lùi (hoặc trùng khi strict=True).

    Không cập nhật mốc prev khi gặp phần tử lỗi để tránh làm sai lệch việc phát hiện
    lỗi cho các phần tử hợp lệ hoặc tiếp theo phía sau.
    """
    bad_idx: list[int] = []
    prev: int | None = None
    for i, ts in enumerate(timestamps_ns):
        if ts <= 0:
            bad_idx.append(i)
            continue
        if prev is not None and (ts <= prev if strict else ts < prev):
            bad_idx.append(i)
            continue
        prev = ts
    return bad_idx


def load_rules(rules_path: Path | None) -> dict[str, Any]:
    """Đọc cấu hình QA an toàn bằng yaml.safe_load(), fallback về mặc định."""
    if rules_path is None:
        return DEFAULT_RULES
    raw = yaml.safe_load(Path(rules_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("rules"), dict):
        raise TypeError(f"File cấu hình QA không hợp lệ: {rules_path}")
    return raw


class _Collector:
    """Thu thập bản ghi kết quả khớp đúng 15 cột của QA_REPORTS_SCHEMA."""

    def __init__(self, run_id: str, stage: str) -> None:
        self.run_id = run_id
        self.stage = stage
        self.rows: list[dict[str, Any]] = []

    def add(
        self,
        *,
        rule_id: str,
        severity: str,
        status: str,
        message: str,
        scene_id: str | None = None,
        frame_id: str | None = None,
        sample_id: str | None = None,
        calibration_id: str | None = None,
        blob_id: str | None = None,
        observed: float | None = None,
        threshold: float | None = None,
        evidence_ref: str | None = None,
    ) -> None:
        self.rows.append(
            {
                "qa_result_id": f"{self.run_id}:{len(self.rows):06d}",
                "run_id": self.run_id,
                "rule_id": rule_id,
                "stage": self.stage,
                "severity": severity,
                "status": status,
                "scene_id": scene_id,
                "frame_id": frame_id,
                "sample_id": sample_id,
                "calibration_id": calibration_id,
                "blob_id": blob_id,
                "observed": None if observed is None else float(observed),
                "threshold": None if threshold is None else float(threshold),
                "message": message,
                "evidence_ref": evidence_ref,
            }
        )


def _rule_status_for_violation(severity: str) -> str:
    return "FAIL" if severity == "ERROR" else "WARN"


def _resolve_blob_path(
    storage_ref: dict[str, Any] | None,
    *,
    raw_root: Path | None,
    blobs_root: Path | None,
) -> tuple[Path | None, str | None]:
    """Giải mã struct storage_ref an toàn bằng safe_resolve_path.

    Trả về (path, error_message). Nếu không áp dụng (archive_member != None hoặc
    root chưa cấu hình), path là None và error_message mô tả lý do.
    """
    if not isinstance(storage_ref, dict):
        return None, "storage_ref thiếu hoặc sai định dạng struct"
    root_name = storage_ref.get("root")
    rel_path = storage_ref.get("relative_path")
    if not rel_path or not isinstance(rel_path, str):
        return None, "storage_ref.relative_path rỗng"
    if root_name == "raw":
        base = raw_root
    elif root_name in {"blobs", "derived"}:
        base = blobs_root
    else:
        return None, f"storage_ref.root không được hỗ trợ: {root_name!r}"
    if base is None:
        return None, f"Chưa truyền thư mục gốc cho root={root_name!r}"
    try:
        resolved = safe_resolve_path(base, rel_path)
    except ValueError as err:
        return None, str(err)
    return resolved, None


def _check_schema(
    store_dir: Path,
    cfg: dict[str, Any],
    collector: _Collector,
) -> dict[str, pa.Table]:
    rule_id = "QA_SCHEMA_001"
    severity = cfg.get("severity", "ERROR")
    fail_status = _rule_status_for_violation(severity)
    check_meta = bool(cfg.get("check_metadata", True))
    allow_empty_ann = bool(cfg.get("allow_empty_annotations", True))

    tables: dict[str, pa.Table] = {}
    violations = 0

    for name, expected_schema in TABLE_SCHEMAS.items():
        path = store_dir / f"{name}.parquet"
        if not path.is_file():
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                message=f"Thiếu bảng bắt buộc: {name}.parquet",
                evidence_ref=f"{name}.parquet",
            )
            continue

        try:
            table = pq.read_table(path)
        except Exception as err:  # noqa: BLE001 - ghi nhận file parquet hỏng vào báo cáo QA
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                message=f"Không đọc được {name}.parquet: {err}",
                evidence_ref=f"{name}.parquet",
            )
            continue

        if not table.schema.equals(expected_schema, check_metadata=check_meta):
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                message=f"Schema hoặc metadata không khớp v{SCHEMA_VERSION} ở {name}.parquet",
                evidence_ref=f"{name}.parquet",
            )
            continue

        tables[name] = table

        if name in DATA_TABLES and table.num_rows == 0:
            if name == "annotations" and allow_empty_ann:
                continue
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                observed=0.0,
                threshold=1.0,
                message=f"Bảng dữ liệu {name}.parquet rỗng (0 dòng)",
                evidence_ref=f"{name}.parquet",
            )

        for col_name, expected_len in GEOMETRY_LENGTHS.get(name, {}).items():
            col = table[col_name]
            for idx, val in enumerate(col.to_pylist()):
                if val is not None and len(val) != expected_len:
                    violations += 1
                    collector.add(
                        rule_id=rule_id,
                        severity=severity,
                        status=fail_status,
                        observed=float(len(val)),
                        threshold=float(expected_len),
                        message=(
                            f"Sai độ dài cột {name}.{col_name} tại dòng {idx}: "
                            f"{len(val)} != {expected_len}"
                        ),
                        evidence_ref=f"{name}.parquet:{idx}",
                    )

    if violations == 0:
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="PASS",
            observed=float(len(tables)),
            threshold=float(len(TABLE_SCHEMAS)),
            message="Đủ 6 bảng Parquet, khớp schema/metadata v0.1 và độ dài cột hình học.",
        )
    return tables


def _check_links(
    tables: dict[str, pa.Table],
    cfg: dict[str, Any],
    collector: _Collector,
) -> None:
    rule_id = "QA_LINK_001"
    severity = cfg.get("severity", "ERROR")
    fail_status = _rule_status_for_violation(severity)

    if not all(name in tables for name in DATA_TABLES):
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="N/A",
            message="Bỏ qua kiểm tra khóa ngoại vì thiếu bảng dữ liệu hợp lệ ở bước schema.",
        )
        return

    frames_rows = tables["frames"].to_pylist()
    sensors_rows = tables["sensors"].to_pylist()
    samples_rows = tables["sensor_samples"].to_pylist()
    blobs_rows = tables["blobs"].to_pylist()
    ann_rows = tables["annotations"].to_pylist()

    violations = 0

    def _check_unique(table_name: str, keys: list[Any], label: str) -> None:
        nonlocal violations
        seen: set[Any] = set()
        for key in keys:
            if key in seen:
                violations += 1
                collector.add(
                    rule_id=rule_id,
                    severity=severity,
                    status=fail_status,
                    message=f"Trùng khóa chính {label} trong {table_name}: {key!r}",
                    evidence_ref=f"{table_name}.parquet",
                )
            else:
                seen.add(key)

    _check_unique("frames", [r["frame_id"] for r in frames_rows], "frame_id")
    _check_unique(
        "sensors",
        [(r["sensor_id"], r["calibration_id"]) for r in sensors_rows],
        "(sensor_id, calibration_id)",
    )
    _check_unique("sensor_samples", [r["sample_id"] for r in samples_rows], "sample_id")
    _check_unique("blobs", [r["blob_id"] for r in blobs_rows], "blob_id")
    _check_unique("annotations", [r["annotation_id"] for r in ann_rows], "annotation_id")

    frame_to_scene = {r["frame_id"]: r["scene_id"] for r in frames_rows}
    sensor_pairs = {(r["sensor_id"], r["calibration_id"]) for r in sensors_rows}
    sample_ids = {r["sample_id"] for r in samples_rows}
    blob_ids = {r["blob_id"] for r in blobs_rows}

    for row in samples_rows:
        fid = row["frame_id"]
        if fid is not None:
            if fid not in frame_to_scene:
                violations += 1
                collector.add(
                    rule_id=rule_id,
                    severity=severity,
                    status=fail_status,
                    scene_id=row["scene_id"],
                    frame_id=fid,
                    sample_id=row["sample_id"],
                    message=f"sensor_samples.frame_id mồ côi: {fid}",
                )
            elif frame_to_scene[fid] != row["scene_id"]:
                violations += 1
                collector.add(
                    rule_id=rule_id,
                    severity=severity,
                    status=fail_status,
                    scene_id=row["scene_id"],
                    frame_id=fid,
                    sample_id=row["sample_id"],
                    message=(
                        f"Lệch scene_id giữa sensor_samples ({row['scene_id']}) "
                        f"và frames ({frame_to_scene[fid]})"
                    ),
                )
        cid = row["calibration_id"]
        if cid is not None and (row["sensor_id"], cid) not in sensor_pairs:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                scene_id=row["scene_id"],
                frame_id=fid,
                sample_id=row["sample_id"],
                calibration_id=cid,
                message=f"Không tìm thấy cặp (sensor_id, calibration_id) trong sensors: ({row['sensor_id']}, {cid})",
            )

    for row in blobs_rows:
        if row["sample_id"] not in sample_ids:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                sample_id=row["sample_id"],
                blob_id=row["blob_id"],
                message=f"blobs.sample_id mồ côi: {row['sample_id']}",
            )
        parent_blob = row["derived_from_blob_id"]
        if parent_blob is not None and parent_blob not in blob_ids:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                sample_id=row["sample_id"],
                blob_id=row["blob_id"],
                message=f"blobs.derived_from_blob_id mồ côi: {parent_blob}",
            )

    for row in ann_rows:
        fid = row["frame_id"]
        sid = row["sample_id"]
        if fid is None and sid is None:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                message=f"Annotation không gắn frame_id lẫn sample_id: {row['annotation_id']}",
            )
        if fid is not None and fid not in frame_to_scene:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                frame_id=fid,
                message=f"annotations.frame_id mồ côi: {fid} ({row['annotation_id']})",
            )
        if sid is not None and sid not in sample_ids:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                sample_id=sid,
                message=f"annotations.sample_id mồ côi: {sid} ({row['annotation_id']})",
            )

    if violations == 0:
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="PASS",
            observed=0.0,
            threshold=0.0,
            message="Toàn bộ khóa chính và liên kết khóa ngoại giữa 5 bảng dữ liệu hợp lệ.",
        )


def _check_timestamps(
    tables: dict[str, pa.Table],
    cfg: dict[str, Any],
    collector: _Collector,
) -> None:
    rule_id = "QA_TIME_001"
    severity = cfg.get("severity", "ERROR")
    fail_status = _rule_status_for_violation(severity)
    strict = bool(cfg.get("strict", False))

    if "sensor_samples" not in tables:
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="N/A",
            message="Bỏ qua kiểm tra timestamp vì thiếu bảng sensor_samples.",
        )
        return

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in tables["sensor_samples"].to_pylist():
        grouped[(row["scene_id"], row["stream_id"])].append(row)

    violations = 0
    for (scene_id, stream_id), rows in grouped.items():
        ts_list = [r["timestamp_ns"] for r in rows]
        for bad_pos in check_monotonic_timestamps(ts_list, strict=strict):
            violations += 1
            bad_row = rows[bad_pos]
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                scene_id=scene_id,
                frame_id=bad_row["frame_id"],
                sample_id=bad_row["sample_id"],
                observed=float(bad_row["timestamp_ns"]),
                threshold=0.0,
                message=(
                    f"Timestamp không hợp lệ/nhảy lùi ở ({scene_id}, {stream_id}) "
                    f"vị trí {bad_pos}: {bad_row['timestamp_ns']}"
                ),
            )

    if violations == 0:
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="PASS",
            observed=float(len(grouped)),
            threshold=0.0,
            message=f"Timestamp đơn điệu hợp lệ trên toàn bộ {len(grouped)} luồng (scene, stream).",
        )


def _check_calibration_and_geometry(
    tables: dict[str, pa.Table],
    cfg: dict[str, Any],
    collector: _Collector,
) -> None:
    rule_id = "QA_CALIB_001"
    severity = cfg.get("severity", "ERROR")
    fail_status = _rule_status_for_violation(severity)
    se3_tol = float(cfg.get("se3_tol", 1e-3))
    quat_tol = float(cfg.get("quat_tol", 1e-3))
    min_focal = float(cfg.get("min_focal", 0.0))
    min_box_dim = float(cfg.get("min_box_dim", 0.0))

    if not all(name in tables for name in ("frames", "sensors", "sensor_samples", "annotations")):
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="N/A",
            message="Bỏ qua kiểm tra hình học/calibration vì thiếu bảng cần thiết.",
        )
        return

    violations = 0
    checked_matrices = 0

    for row in tables["sensors"].to_pylist():
        ext = row["extrinsic_t_ego"]
        if ext is not None:
            checked_matrices += 1
            if not check_extrinsic_matrix(ext, tol=se3_tol):
                violations += 1
                collector.add(
                    rule_id=rule_id,
                    severity=severity,
                    status=fail_status,
                    calibration_id=row["calibration_id"],
                    threshold=se3_tol,
                    message=f"sensors.extrinsic_t_ego không hợp lệ SE(3): {row['calibration_id']}",
                )
        intr = row["intrinsic_k"]
        if intr is not None and len(intr) == 9:
            fx, fy = float(intr[0]), float(intr[4])
            if not (np.isfinite(fx) and np.isfinite(fy) and fx > min_focal and fy > min_focal):
                violations += 1
                collector.add(
                    rule_id=rule_id,
                    severity=severity,
                    status=fail_status,
                    calibration_id=row["calibration_id"],
                    observed=min(fx, fy),
                    threshold=min_focal,
                    message=f"sensors.intrinsic_k có tiêu cự không hợp lệ (fx={fx}, fy={fy})",
                )

    for row in tables["frames"].to_pylist():
        pose = row["ego_pose_4x4"]
        if pose is not None:
            checked_matrices += 1
            if not check_extrinsic_matrix(pose, tol=se3_tol):
                violations += 1
                collector.add(
                    rule_id=rule_id,
                    severity=severity,
                    status=fail_status,
                    scene_id=row["scene_id"],
                    frame_id=row["frame_id"],
                    threshold=se3_tol,
                    message=f"frames.ego_pose_4x4 không hợp lệ SE(3): {row['frame_id']}",
                )

    for row in tables["sensor_samples"].to_pylist():
        pose = row["ego_pose_4x4"]
        if pose is not None:
            checked_matrices += 1
            if not check_extrinsic_matrix(pose, tol=se3_tol):
                violations += 1
                collector.add(
                    rule_id=rule_id,
                    severity=severity,
                    status=fail_status,
                    scene_id=row["scene_id"],
                    frame_id=row["frame_id"],
                    sample_id=row["sample_id"],
                    threshold=se3_tol,
                    message=f"sensor_samples.ego_pose_4x4 không hợp lệ SE(3): {row['sample_id']}",
                )

    for row in tables["annotations"].to_pylist():
        if row["annotation_type"] != "box_3d":
            continue
        dims = row["size_lwh"]
        if dims is not None and len(dims) == 3:
            min_d = float(min(dims))
            if not (all(np.isfinite(dims)) and min_d > min_box_dim):
                violations += 1
                collector.add(
                    rule_id=rule_id,
                    severity=severity,
                    status=fail_status,
                    frame_id=row["frame_id"],
                    sample_id=row["sample_id"],
                    observed=min_d,
                    threshold=min_box_dim,
                    message=f"box_3d size_lwh không hợp lệ ở {row['annotation_id']}: {dims}",
                )
        quat = row["quaternion_xyzw"]
        if quat is not None and len(quat) == 4:
            q_arr = np.asarray(quat, dtype=np.float64)
            norm = float(np.linalg.norm(q_arr)) if np.all(np.isfinite(q_arr)) else float("nan")
            if not np.isfinite(norm) or abs(norm - 1.0) > quat_tol:
                violations += 1
                collector.add(
                    rule_id=rule_id,
                    severity=severity,
                    status=fail_status,
                    frame_id=row["frame_id"],
                    sample_id=row["sample_id"],
                    observed=norm if np.isfinite(norm) else None,
                    threshold=1.0,
                    message=f"box_3d quaternion_xyzw chưa chuẩn hóa ở {row['annotation_id']}: norm={norm}",
                )

    if violations == 0:
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="PASS",
            observed=float(checked_matrices),
            threshold=se3_tol,
            message=f"Hình học & calibration hợp lệ ({checked_matrices} ma trận SE(3) + camera intrinsics + box_3d).",
        )


def _check_blobs_integrity(
    tables: dict[str, pa.Table],
    cfg: dict[str, Any],
    collector: _Collector,
    *,
    raw_root: Path | None,
    blobs_root: Path | None,
) -> None:
    rule_id = "QA_BLOB_001"
    severity = cfg.get("severity", "ERROR")
    fail_status = _rule_status_for_violation(severity)
    verify_sha = bool(cfg.get("verify_sha256", True))
    verify_size = bool(cfg.get("verify_raw_bytes", True))

    if "blobs" not in tables:
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="N/A",
            message="Bỏ qua kiểm tra blob vì thiếu bảng blobs.",
        )
        return
    if raw_root is None and blobs_root is None:
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="N/A",
            message="Chưa truyền --raw-root hoặc --blobs-root để kiểm tra file vật lý và SHA-256.",
        )
        return

    violations = 0
    checked = 0
    skipped_archive = 0

    for row in tables["blobs"].to_pylist():
        ref = row["storage_ref"]
        if isinstance(ref, dict) and ref.get("archive_member") is not None:
            skipped_archive += 1
            continue

        resolved, err = _resolve_blob_path(ref, raw_root=raw_root, blobs_root=blobs_root)
        if err is not None or resolved is None:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                sample_id=row["sample_id"],
                blob_id=row["blob_id"],
                message=f"Đường dẫn storage_ref không an toàn/hợp lệ: {err}",
                evidence_ref=str(ref.get("relative_path")) if isinstance(ref, dict) else None,
            )
            continue

        if not resolved.is_file():
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                sample_id=row["sample_id"],
                blob_id=row["blob_id"],
                message=f"File blob không tồn tại: {ref.get('relative_path')}",
                evidence_ref=str(ref.get("relative_path")),
            )
            continue

        checked += 1
        actual_size = resolved.stat().st_size
        expected_size = row["raw_bytes"] if row["derived_from_blob_id"] is None else row["comp_bytes"]
        if verify_size and expected_size is not None and actual_size != expected_size:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                sample_id=row["sample_id"],
                blob_id=row["blob_id"],
                observed=float(actual_size),
                threshold=float(expected_size),
                message=f"Sai kích thước file blob ({actual_size} != {expected_size}): {ref.get('relative_path')}",
                evidence_ref=str(ref.get("relative_path")),
            )

        if verify_sha:
            actual_sha = sha256_file(resolved)
            if actual_sha != row["sha256"]:
                violations += 1
                collector.add(
                    rule_id=rule_id,
                    severity=severity,
                    status=fail_status,
                    sample_id=row["sample_id"],
                    blob_id=row["blob_id"],
                    message=f"SHA-256 không khớp cho {ref.get('relative_path')}",
                    evidence_ref=str(ref.get("relative_path")),
                )

    if violations == 0:
        if checked == 0 and skipped_archive > 0:
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status="N/A",
                observed=float(skipped_archive),
                message=f"Toàn bộ {skipped_archive} blob nằm trong archive (.zip/.tgz), chưa hỗ trợ kiểm tra trực tiếp ở MVP.",
            )
        else:
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status="PASS",
                observed=float(checked),
                threshold=0.0,
                message=f"Toàn bộ {checked} file blob hợp lệ (an toàn đường dẫn, tồn tại, kích thước & SHA-256 khớp).",
            )


def _check_lidar_blobs(
    tables: dict[str, pa.Table],
    cfg: dict[str, Any],
    collector: _Collector,
    *,
    raw_root: Path | None,
    blobs_root: Path | None,
) -> None:
    rule_id = "QA_SENSOR_001"
    severity = cfg.get("severity", "ERROR")
    fail_status = _rule_status_for_violation(severity)
    encodings: dict[str, int] = dict(cfg.get("lidar_encodings", {"kitti_f32x4": 4, "nuscenes_f32x5": 5}))
    max_blobs = int(cfg.get("max_lidar_blobs", 0))

    if "blobs" not in tables or (raw_root is None and blobs_root is None):
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="N/A",
            message="Bỏ qua kiểm tra LiDAR vì thiếu bảng blobs hoặc chưa truyền thư mục gốc dữ liệu.",
        )
        return

    lidar_rows = [
        row
        for row in tables["blobs"].to_pylist()
        if row["encoding"] in encodings and row["derived_from_blob_id"] is None
    ]
    if not lidar_rows:
        collector.add(
            rule_id=rule_id,
            severity=severity,
            status="N/A",
            message="Không có blob LiDAR gốc khớp cấu hình encoding để kiểm tra.",
        )
        return

    if max_blobs > 0:
        lidar_rows = lidar_rows[:max_blobs]

    violations = 0
    checked = 0

    for row in lidar_rows:
        ref = row["storage_ref"]
        if isinstance(ref, dict) and ref.get("archive_member") is not None:
            continue
        resolved, err = _resolve_blob_path(ref, raw_root=raw_root, blobs_root=blobs_root)
        if err is not None or resolved is None or not resolved.is_file():
            continue  # Lỗi đường dẫn/file thiếu đã được QA_BLOB_001 ghi nhận

        cols = int(encodings[row["encoding"]])
        stride = cols * 4  # float32 = 4 bytes
        raw_bytes = resolved.read_bytes()
        checked += 1

        if len(raw_bytes) == 0:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                sample_id=row["sample_id"],
                blob_id=row["blob_id"],
                observed=0.0,
                threshold=1.0,
                message=f"Point cloud LiDAR rỗng (0 byte): {ref.get('relative_path')}",
                evidence_ref=str(ref.get("relative_path")),
            )
            continue

        if len(raw_bytes) % stride != 0:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                sample_id=row["sample_id"],
                blob_id=row["blob_id"],
                observed=float(len(raw_bytes)),
                threshold=float(stride),
                message=(
                    f"Kích thước blob LiDAR ({len(raw_bytes)} B) không chia hết cho "
                    f"{cols}×float32 ({stride} B): {ref.get('relative_path')}"
                ),
                evidence_ref=str(ref.get("relative_path")),
            )
            continue

        pts = np.frombuffer(raw_bytes, dtype=np.float32).reshape(-1, cols)
        non_finite = int(np.count_nonzero(~np.isfinite(pts)))
        if non_finite > 0:
            violations += 1
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status=fail_status,
                sample_id=row["sample_id"],
                blob_id=row["blob_id"],
                observed=float(non_finite),
                threshold=0.0,
                message=f"Point cloud LiDAR chứa {non_finite} giá trị NaN/Inf: {ref.get('relative_path')}",
                evidence_ref=str(ref.get("relative_path")),
            )

    if violations == 0:
        if checked == 0:
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status="N/A",
                message="Không có file LiDAR vật lý nào kiểm tra được trực tiếp.",
            )
        else:
            collector.add(
                rule_id=rule_id,
                severity=severity,
                status="PASS",
                observed=float(checked),
                threshold=0.0,
                message=f"Toàn bộ {checked} blob LiDAR không rỗng và không chứa NaN/Inf.",
            )


def _write_qa_parquet(store_dir: Path, rows: list[dict[str, Any]]) -> Path:
    """Ghi qa_reports.parquet nguyên tử theo đúng QA_REPORTS_SCHEMA + metadata."""
    store_dir.mkdir(parents=True, exist_ok=True)
    out_path = store_dir / "qa_reports.parquet"
    table = (
        pa.Table.from_pylist(rows, schema=QA_REPORTS_SCHEMA)
        if rows
        else QA_REPORTS_SCHEMA.empty_table()
    )
    with NamedTemporaryFile(dir=store_dir, prefix=".qa_reports_", suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        pq.write_table(table, tmp_path, compression="zstd", compression_level=1)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


def validate(
    store_dir: Path,
    rules_path: Path | None = None,
    raw_root: Path | None = None,
    *,
    blobs_root: Path | None = None,
    stage: str = "pre",
    report_path: Path | None = None,
    write_parquet: bool = True,
) -> dict[str, Any]:
    """Chạy QA Pre/Post trên kho 6 bảng Parquet, ghi qa_reports.parquet và JSON."""
    store_dir = Path(store_dir).resolve()
    raw_root_resolved = Path(raw_root).resolve() if raw_root is not None else None
    blobs_root_resolved = Path(blobs_root).resolve() if blobs_root is not None else None
    rules_doc = load_rules(rules_path)
    rules_cfg: dict[str, dict[str, Any]] = rules_doc["rules"]

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: UP017 (Python 3.10)
    run_id = f"qa-{stage}-{ts_tag}-{uuid.uuid4().hex[:8]}"
    collector = _Collector(run_id=run_id, stage=stage)

    tables: dict[str, pa.Table] = {}
    if rules_cfg.get("QA_SCHEMA_001", {}).get("enabled", True):
        tables = _check_schema(store_dir, rules_cfg.get("QA_SCHEMA_001", {}), collector)
    else:
        for name in TABLE_SCHEMAS:
            p = store_dir / f"{name}.parquet"
            if p.is_file():
                tables[name] = pq.read_table(p)

    if rules_cfg.get("QA_LINK_001", {}).get("enabled", True):
        _check_links(tables, rules_cfg.get("QA_LINK_001", {}), collector)

    if rules_cfg.get("QA_TIME_001", {}).get("enabled", True):
        _check_timestamps(tables, rules_cfg.get("QA_TIME_001", {}), collector)

    if rules_cfg.get("QA_CALIB_001", {}).get("enabled", True):
        _check_calibration_and_geometry(tables, rules_cfg.get("QA_CALIB_001", {}), collector)

    if rules_cfg.get("QA_BLOB_001", {}).get("enabled", True):
        _check_blobs_integrity(
            tables,
            rules_cfg.get("QA_BLOB_001", {}),
            collector,
            raw_root=raw_root_resolved,
            blobs_root=blobs_root_resolved,
        )

    if rules_cfg.get("QA_SENSOR_001", {}).get("enabled", True):
        _check_lidar_blobs(
            tables,
            rules_cfg.get("QA_SENSOR_001", {}),
            collector,
            raw_root=raw_root_resolved,
            blobs_root=blobs_root_resolved,
        )

    if write_parquet and store_dir.is_dir():
        _write_qa_parquet(store_dir, collector.rows)

    counts = {"PASS": 0, "FAIL": 0, "WARN": 0, "N/A": 0}
    blocking_errors = 0
    per_rule: dict[str, dict[str, int]] = {}
    for row in collector.rows:
        st = row["status"]
        counts[st] = counts.get(st, 0) + 1
        rule_bucket = per_rule.setdefault(row["rule_id"], {"PASS": 0, "FAIL": 0, "WARN": 0, "N/A": 0})
        rule_bucket[st] = rule_bucket.get(st, 0) + 1
        if row["severity"] == "ERROR" and st == "FAIL":
            blocking_errors += 1

    try:
        display_store = store_dir.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        display_store = store_dir.name

    has_blocking = blocking_errors > 0
    report: dict[str, Any] = {
        "run_id": run_id,
        "schema_version": SCHEMA_VERSION,
        "rules_version": str(rules_doc.get("version", "0.1.0")),
        "stage": stage,
        "store_dir": display_store,
        "overall_status": "FAIL" if has_blocking else "PASS",
        "has_blocking_error": has_blocking,
        "summary": {**counts, "blocking_errors": blocking_errors, "total_records": len(collector.rows)},
        "rules_summary": per_rule,
        "findings": [r for r in collector.rows if r["status"] in {"FAIL", "WARN"}],
    }

    if report_path is not None:
        out_json = Path(report_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Chạy QA kiểm định 6 bảng Parquet.")
    parser.add_argument("--store", type=Path, required=True, help="Thư mục chứa 6 bảng Parquet")
    parser.add_argument("--rules", type=Path, default=Path("configs/qa_rules.yaml"))
    parser.add_argument("--raw-root", type=Path, default=Path("data_raw"))
    parser.add_argument("--blobs-root", type=Path, default=None)
    parser.add_argument("--stage", choices=("pre", "post"), default="pre")
    parser.add_argument("--out", type=Path, default=None, help="Đường dẫn xuất qa_report.json")
    parser.add_argument("--no-write-parquet", action="store_true")
    args = parser.parse_args(argv)

    rules_file = args.rules if args.rules and args.rules.is_file() else None
    raw_dir = args.raw_root if args.raw_root and args.raw_root.is_dir() else None
    report = validate(
        store_dir=args.store,
        rules_path=rules_file,
        raw_root=raw_dir,
        blobs_root=args.blobs_root,
        stage=args.stage,
        report_path=args.out,
        write_parquet=not args.no_write_parquet,
    )

    s = report["summary"]
    print(
        f"[{report['overall_status']}] run_id={report['run_id']} stage={report['stage']} "
        f"PASS={s['PASS']} FAIL={s['FAIL']} WARN={s['WARN']} N/A={s['N/A']} "
        f"blocking={s['blocking_errors']}"
    )
    if args.out is not None:
        print(f"Report JSON: {args.out}")
    return 1 if report["has_blocking_error"] else 0


if __name__ == "__main__":
    sys.exit(main())
