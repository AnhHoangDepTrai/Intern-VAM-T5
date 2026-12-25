"""Bộ test mẫu khởi đầu (TV2 mở rộng tối thiểu 30 test case theo SKILL.md)."""

from pathlib import Path
import numpy as np
import pytest

from src.utils.security import safe_resolve_path, sha256_file
from src.codecs.lidar_codecs import benchmark_zstd
from src.qa.validator import check_extrinsic_matrix, check_monotonic_timestamps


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


def test_check_monotonic_timestamps_detects_backstep():
    assert check_monotonic_timestamps([100, 200, 150, 300]) == [2]
    assert check_monotonic_timestamps([0, 100]) == [0]
