"""Kiểm định chất lượng tự động (QA) trên 6 bảng Parquet cốt lõi."""

import numpy as np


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


if __name__ == "__main__":
    print("Triển khai full QA pipeline (DuckDB/Pandera) cho 6 bảng Parquet tại đây.")
