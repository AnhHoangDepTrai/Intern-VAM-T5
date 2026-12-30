"""Giao diện chuẩn cho mọi adapter chuyển đổi dataset về schema 6 bảng chung."""

from abc import ABC, abstractmethod
from pathlib import Path


class BaseDatasetAdapter(ABC):
    """Mỗi dataset (nuScenes, KITTI Raw, Waymo, PHENIKAA, KITScenes) kế thừa lớp này."""

    def __init__(
        self, raw_dir: Path, store_dir: Path | None = None, *, out_dir: Path | None = None
    ) -> None:
        if (store_dir is None) == (out_dir is None):
            raise TypeError("Truyền đúng một thư mục store_dir hoặc out_dir.")
        self.raw_dir = Path(raw_dir).resolve()
        self.store_dir = Path(store_dir if store_dir is not None else out_dir).resolve()

    @property
    def out_dir(self) -> Path:
        """Tên cũ của thư mục chứa trực tiếp các bảng của dataset."""
        return self.store_dir

    @abstractmethod
    def ingest(self, max_scenes: int | None = 1, *, force: bool = False) -> None:
        """Chuẩn hóa dữ liệu nguồn vào self.store_dir. Bảng QA do bước QA ghi."""

    @property
    def raw_root(self) -> Path:
        """A dataset directory inside data_raw still produces project-relative refs."""
        for path in (self.raw_dir, *self.raw_dir.parents):
            if path.name == "data_raw":
                return path
        return self.raw_dir.parent if self.raw_dir.is_file() else self.raw_dir

    def raw_ref(self, path: Path, member: str | None = None) -> dict:
        return {
            "root": "raw",
            "relative_path": path.resolve().relative_to(self.raw_root).as_posix(),
            "archive_member": member,
        }


def run_cli(adapter_class: type[BaseDatasetAdapter], dataset: str) -> None:
    from argparse import ArgumentParser
    from time import perf_counter

    from src.schema import canonical_store_dir

    parser = ArgumentParser(description=adapter_class.__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data_raw"))
    parser.add_argument("--store-dir", type=Path)
    parser.add_argument("--max-scenes", type=int, default=1, help="0 = all scenes")
    parser.add_argument("--force", action="store_true", help="Read archives again even on a cache hit")
    args = parser.parse_args()
    if args.max_scenes < 0:
        parser.error("--max-scenes must be non-negative")
    store = args.store_dir or canonical_store_dir(dataset)
    start = perf_counter()
    adapter = adapter_class(args.raw_dir, store)
    if args.force:
        adapter.ingest(args.max_scenes or None, force=True)
    else:
        adapter.ingest(args.max_scenes or None)
    print(f"{dataset} -> {store} ({perf_counter() - start:.3f} s)")
