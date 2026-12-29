"""[TV1] Adapter mẫu cho nuScenes (chạy trên v1.0-mini)."""

from pathlib import Path

from src.adapters.base import BaseDatasetAdapter


class NuScenesAdapter(BaseDatasetAdapter):
    def ingest(self, max_scenes: int = 1) -> None:
        raise NotImplementedError("TV1 triển khai parser nuScenes mini tại đây.")


if __name__ == "__main__":
    NuScenesAdapter(Path("data_raw/nuscenes"), Path("data_unified/tables/nuscenes")).ingest()
