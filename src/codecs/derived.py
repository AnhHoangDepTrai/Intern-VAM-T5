"""Ghi bản nén vào data_unified/blobs/ và thêm dòng tương ứng vào blobs.parquet."""

import os
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from src.adapters.store import _exclusive_writer, _write
from src.utils.security import safe_resolve_path


def save_derived(store_dir: Path, blobs_root: Path, items: Iterable[tuple[bytes, dict]]) -> int:
    """Ghi các cặp (byte nén, dòng blobs) mà codec.encode trả về. Trả số dòng đã ghi.

    File nén được ghi trước, blobs.parquet thay sau cùng, nên lỗi giữa chừng không để lại
    dòng trỏ tới file chưa có. Ghi lại cùng blob_id sẽ thay dòng cũ, không nhân đôi.
    """
    store_dir, blobs_root = Path(store_dir), Path(blobs_root)
    table = store_dir / "blobs.parquet"
    with _exclusive_writer(store_dir):
        rows = {row["blob_id"]: row for row in pq.read_table(table).to_pylist()}
        originals = {key for key, row in rows.items() if row["derived_from_blob_id"] is None}
        saved = set()
        for encoded, record in items:
            blob_id, ref = record["blob_id"], record["storage_ref"]
            if record["derived_from_blob_id"] not in originals or blob_id in originals:
                raise ValueError(f"Bản nén không gắn với blob gốc trong kho: {blob_id}")
            if ref["root"] != "blobs" or sha256(encoded).hexdigest() != record["sha256"]:
                raise ValueError(f"Nơi lưu hoặc SHA-256 không hợp lệ: {blob_id}")
            target = safe_resolve_path(blobs_root, ref["relative_path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            staged = target.with_name(target.name + ".tmp")
            staged.write_bytes(encoded)
            os.replace(staged, target)
            rows[blob_id] = record
            saved.add(blob_id)
        with TemporaryDirectory(dir=store_dir) as staging:
            staged = Path(staging) / table.name
            _write(staged, "blobs", list(rows.values()))
            os.replace(staged, table)
    return len(saved)
