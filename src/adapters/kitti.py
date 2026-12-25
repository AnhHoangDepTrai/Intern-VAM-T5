"""[TV1] Adapter mẫu cho KITTI 3D Object."""

from src.adapters.base import BaseDatasetAdapter


class KittiAdapter(BaseDatasetAdapter):
    def ingest(self, max_scenes: int = 1) -> None:
        raise NotImplementedError("TV1 triển khai parser KITTI tại đây.")
