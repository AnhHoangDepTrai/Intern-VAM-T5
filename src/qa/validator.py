"""[TV3] Kiểm định chất lượng tự động (QA) trên 5 bảng Parquet."""

import numpy as np


def check_extrinsic_matrix(mat_16: list[float], tol: float = 1e-3) -> bool:
    """Đảm bảo ma trận 4x4 có phần quay trực chuẩn (|det(R)| ~ 1)."""
    if len(mat_16) != 16:
        return False
    m = np.asarray(mat_16, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(m)):
        return False
    det_r = float(np.linalg.det(m[:3, :3]))
    return abs(abs(det_r) - 1.0) <= tol


def check_monotonic_timestamps(timestamps_ns: list[int]) -> list[int]:
    """Trả về danh sách vị trí bị nhảy lùi hoặc bằng/nhỏ hơn 0."""
    bad_idx = []
    prev = 0
    for i, ts in enumerate(timestamps_ns):
        if ts <= 0 or ts < prev:
            bad_idx.append(i)
        prev = ts
    return bad_idx


if __name__ == "__main__":
    print("TV3 triển khai full QA pipeline (DuckDB/Pandera) tại đây.")
