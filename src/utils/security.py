"""Tiện ích bảo mật đường dẫn và kiểm tra toàn vẹn dữ liệu dùng chung."""

from hashlib import sha256
from pathlib import Path


def safe_resolve_path(base_dir: Path, target_rel: str) -> Path:
    """Chặn path traversal (../) để đảm bảo file luôn nằm trong thư mục cho phép."""
    base = base_dir.resolve()
    resolved = (base / target_rel).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Đường dẫn không hợp lệ (ngoài vùng cho phép): {target_rel}")
    return resolved


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Tính SHA-256 theo chunk để không tốn RAM với file dữ liệu lớn."""
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()
