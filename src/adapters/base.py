"""[TV1] Giao diện chuẩn cho mọi adapter chuyển đổi dataset về schema chung."""

from abc import ABC, abstractmethod
from pathlib import Path


class BaseDatasetAdapter(ABC):
    """Mỗi dataset (nuScenes, KITTI, Waymo, PHENIKAA) kế thừa lớp này."""

    def __init__(self, raw_dir: Path, out_dir: Path) -> None:
        self.raw_dir = Path(raw_dir).resolve()
        self.out_dir = Path(out_dir).resolve()

    @abstractmethod
    def ingest(self, max_scenes: int = 1) -> None:
        """Đọc dữ liệu mẫu và ghi ra 5 bảng Parquet trong self.out_dir."""
