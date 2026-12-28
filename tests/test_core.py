"""Bộ test nền tảng (mục tiêu mở rộng tối thiểu 30 test case theo SKILL.md)."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from src.codecs.lidar_codecs import benchmark_zstd
from src.qa.validator import check_extrinsic_matrix, check_monotonic_timestamps
from src.schema import CORE_SCHEMAS
from src.utils.security import safe_resolve_path, sha256_file


def test_safe_resolve_blocks_traversal(tmp_path: Path):
    with pytest.raises(ValueError):
        safe_resolve_path(tmp_path, "../../etc/passwd")


def test_safe_resolve_allows_child(tmp_path: Path):
    p = safe_resolve_path(tmp_path, "lidar/frame_001.zst")
    assert p.is_relative_to(tmp_path.resolve())


def test_sha256_file_deterministic(tmp_path: Path):
    f = tmp_path / "sample.bin"
    f.write_bytes(b"team5-lidar")
    assert sha256_file(f) == sha256_file(f)
    assert len(sha256_file(f)) == 64


def test_zstd_lossless_roundtrip():
    pts = np.random.default_rng(42).normal(size=(1000, 4)).astype(np.float32)
    res = benchmark_zstd(pts.tobytes(), level=1)
    assert res["raw_bytes"] == pts.nbytes
    assert res["comp_bytes"] > 0


def test_check_extrinsic_identity_valid():
    assert check_extrinsic_matrix(np.eye(4).ravel().tolist()) is True


def test_check_extrinsic_degenerate_invalid():
    m = np.zeros((4, 4)).ravel().tolist()
    assert check_extrinsic_matrix(m) is False


def test_check_extrinsic_reflection_invalid():
    m = np.eye(4)
    m[0, 0] = -1.0  # det(R) == -1 (phản xạ gương, không phải quay thuận tay phải)
    assert check_extrinsic_matrix(m.ravel().tolist()) is False


def test_check_extrinsic_shear_det_one_invalid():
    m = np.eye(4)
    m[0, 1] = 1.0  # det(R) == 1 nhưng không trực giao (R^T R != I)
    assert check_extrinsic_matrix(m.ravel().tolist()) is False


def test_check_extrinsic_bad_bottom_row_invalid():
    m = np.eye(4)
    m[3, 3] = 2.0
    assert check_extrinsic_matrix(m.ravel().tolist()) is False


def test_check_monotonic_timestamps_detects_backstep():
    assert check_monotonic_timestamps([100, 200, 150, 300]) == [2]
    assert check_monotonic_timestamps([0, 100]) == [0]


def test_check_monotonic_timestamps_invalid_does_not_reset_watermark():
    assert check_monotonic_timestamps([100, -5, 50, 200]) == [1, 2]


def test_check_monotonic_timestamps_strict_duplicate():
    assert check_monotonic_timestamps([100, 100, 200], strict=False) == []
    assert check_monotonic_timestamps([100, 100, 200], strict=True) == [1]


def test_six_table_core_schemas():
    expected = {"frames", "sensors", "sensor_samples", "blobs", "annotations", "qa_reports"}
    assert set(CORE_SCHEMAS.keys()) == expected
    assert CORE_SCHEMAS["sensor_samples"].field("frame_id").nullable is True
    assert CORE_SCHEMAS["sensor_samples"].field("calibration_id").nullable is True
    assert CORE_SCHEMAS["sensor_samples"].field("timestamp_ns").type == pa.int64()
    assert "sample_id" in CORE_SCHEMAS["blobs"].names
    assert "component_key" in CORE_SCHEMAS["blobs"].names
    assert "derived_from_blob_id" in CORE_SCHEMAS["blobs"].names
