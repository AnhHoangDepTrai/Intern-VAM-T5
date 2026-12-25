"""[TV1] Adapter mẫu cho Waymo Perception v2 subset."""

from src.adapters.base import BaseDatasetAdapter


class WaymoAdapter(BaseDatasetAdapter):
    def ingest(self, max_scenes: int = 1) -> None:
        raise NotImplementedError("TV1 triển khai parser Waymo v2 subset tại đây.")
