"""Giao diện chuẩn cho mọi adapter chuyển đổi dataset về schema 6 bảng chung."""

from abc import ABC, abstractmethod
from pathlib import Path


class BaseDatasetAdapter(ABC):
    """Mỗi dataset (nuScenes, KITTI Raw, Waymo, PHENIKAA, KITScenes) kế thừa lớp này."""

    def __init__(self, raw_dir: Path, out_dir: Path) -> None:
        self.raw_dir = Path(raw_dir).resolve()
        self.out_dir = Path(out_dir).resolve()

    @abstractmethod
    def ingest(self, max_scenes: int = 1) -> None:
        """Đọc dữ liệu mẫu và ghi ra 6 bảng Parquet trong self.out_dir (qa_reports để rỗng, bước QA ghi kết quả)."""
