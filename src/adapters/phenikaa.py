"""[TV1] Adapter mẫu cho PHENIKAA dataset."""

from src.adapters.base import BaseDatasetAdapter


class PhenikaaAdapter(BaseDatasetAdapter):
    def ingest(self, max_scenes: int = 1) -> None:
        raise NotImplementedError("TV1 triển khai parser PHENIKAA tại đây.")
