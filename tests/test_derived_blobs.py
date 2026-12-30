"""Kiểm thử ghi bản nén vào kho bằng kho giả của test QA."""

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.codecs.derived import save_derived
from src.codecs.registry import get_codec
from src.qa.validator import validate
from tests.test_qa import _build_valid_store


@pytest.fixture
def store(tmp_path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    return store_dir, raw_root, tmp_path / "blobs"


def rows(store_dir):
    return pq.read_table(store_dir / "blobs.parquet").to_pylist()


def lidar(store_dir, raw_root):
    """Dòng blobs gốc của LiDAR và byte của nó."""
    row = next(r for r in rows(store_dir) if r["encoding"] == "kitti_f32x4")
    payload = (raw_root / row["storage_ref"]["relative_path"]).read_bytes()
    return {**row, "dataset": "kitti"}, payload


def test_save_then_read(store):
    store_dir, raw_root, blobs_root = store
    meta, payload = lidar(store_dir, raw_root)
    assert save_derived(store_dir, blobs_root, [get_codec("zstd").encode(payload, meta)]) == 1

    saved = next(r for r in rows(store_dir) if r["derived_from_blob_id"])
    encoded = (blobs_root / saved["storage_ref"]["relative_path"]).read_bytes()
    assert get_codec(saved["codec"]).decode(encoded, saved) == payload
    # QA đọc cùng file đó và so kích thước, mã băm, liên kết với blob gốc.
    report = validate(store_dir, raw_root=raw_root, blobs_root=blobs_root, stage="post")
    assert report["overall_status"] == "PASS"
    assert not (store_dir / ".ingest.lock").exists()


def test_save_twice_no_duplicates(store):
    store_dir, raw_root, blobs_root = store
    meta, payload = lidar(store_dir, raw_root)
    items = [get_codec("zstd").encode(payload, meta, {"level": level}) for level in (1, 3)]
    save_derived(store_dir, blobs_root, items)
    first = rows(store_dir)
    save_derived(store_dir, blobs_root, items)
    assert sorted(r["blob_id"] for r in rows(store_dir)) == sorted(r["blob_id"] for r in first)
    assert len([r for r in first if r["derived_from_blob_id"]]) == 2


def test_original_rows_untouched(store):
    store_dir, raw_root, blobs_root = store
    before = rows(store_dir)
    meta, payload = lidar(store_dir, raw_root)
    save_derived(store_dir, blobs_root, [get_codec("zstd").encode(payload, meta)])
    assert [r for r in rows(store_dir) if not r["derived_from_blob_id"]] == before


@pytest.mark.parametrize(
    "change",
    [
        {"sha256": "0" * 64},
        {"derived_from_blob_id": "missing"},
        {"storage_ref": {"root": "blobs", "relative_path": "../outside.zst"}},
        {"storage_ref": {"root": "raw", "relative_path": "kitti/a.zst"}},
    ],
)
def test_bad_record_leaves_table_unchanged(store, change):
    store_dir, raw_root, blobs_root = store
    before = rows(store_dir)
    meta, payload = lidar(store_dir, raw_root)
    good = get_codec("zstd").encode(payload, meta, {"level": 1})
    encoded, record = get_codec("zstd").encode(payload, meta)
    with pytest.raises(ValueError):
        save_derived(store_dir, blobs_root, [good, (encoded, {**record, **change})])
    assert rows(store_dir) == before
    assert not (store_dir / ".ingest.lock").exists()


def test_derived_row_cannot_replace_original(store):
    store_dir, raw_root, blobs_root = store
    meta, payload = lidar(store_dir, raw_root)
    encoded, record = get_codec("zstd").encode(payload, meta)
    with pytest.raises(ValueError):
        save_derived(store_dir, blobs_root, [(encoded, {**record, "blob_id": meta["blob_id"]})])


def test_crash_while_writing_keeps_old_table(store, monkeypatch):
    store_dir, raw_root, blobs_root = store
    before = rows(store_dir)
    meta, payload = lidar(store_dir, raw_root)

    def crash(table, path, **kwargs):
        # Hỏng giữa lúc ghi: file đã có vài byte rồi mới lỗi.
        Path(path).write_bytes(b"PAR1")
        raise OSError("disk full")

    monkeypatch.setattr(pq, "write_table", crash)
    with pytest.raises(OSError, match="disk full"):
        save_derived(store_dir, blobs_root, [get_codec("zstd").encode(payload, meta)])
    assert rows(store_dir) == before
