"""Adapter cho KITTI Raw (_sync): image_00..03, velodyne_points, oxts, tracklet_labels.xml, calib_*.txt."""

from src.adapters.base import BaseDatasetAdapter


class KittiAdapter(BaseDatasetAdapter):
    def ingest(self, max_scenes: int = 1) -> None:
        raise NotImplementedError("Triển khai parser KITTI Raw (_sync) tại đây.")
