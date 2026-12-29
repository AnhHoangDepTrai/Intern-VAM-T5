"""Shared publication of a dataset snapshot. Payloads stay in the raw store."""

import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from src.schema import SCHEMA_VERSION, TABLE_SCHEMAS
from src.utils.security import sha256_file

INGEST_TABLES = ("frames", "sensors", "sensor_samples", "blobs", "annotations")


def checked_member(name: str) -> str:
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"Invalid raw member: {name!r}")
    return path.as_posix()


def blob(sample_id: str, encoding: str, ref: dict, digest: str, size: int) -> dict:
    if size <= 0:
        raise ValueError(f"Empty payload: {sample_id}")
    return {
        "blob_id": f"{sample_id}:original",
        "sample_id": sample_id,
        "component_key": "main",
        "storage_ref": ref,
        "sha256": digest,
        "encoding": encoding,
        "raw_bytes": size,
    }


def _write(path: Path, name: str, rows: list[dict]) -> None:
    schema = TABLE_SCHEMAS[name]
    table = pa.Table.from_pylist(rows, schema=schema)
    for field in schema:
        if not field.nullable and table[field.name].null_count:
            raise ValueError(f"Missing required field: {name}.{field.name}")
    keys = table.column(0)
    if keys.length() != len(keys.unique()):
        raise ValueError(f"Duplicate primary key in {name}")
    pq.write_table(table, path, compression="zstd", compression_level=1)


def _check_links(dataset, tables):
    frames = {r["frame_id"]: r["scene_id"] for r in tables["frames"]}
    if any(row["dataset"] != dataset for row in tables["frames"]):
        raise ValueError(f"Expected frames for {dataset}")
    sensors = {r["calibration_id"]: r["sensor_id"] for r in tables["sensors"]}
    samples = {r["sample_id"] for r in tables["sensor_samples"]}
    for sample in tables["sensor_samples"]:
        frame = sample.get("frame_id")
        calibration = sample.get("calibration_id")
        if frame is not None and frames.get(frame) != sample["scene_id"]:
            raise ValueError(f"Invalid frame reference: {frame}")
        if calibration is not None and sensors.get(calibration) != sample["sensor_id"]:
            raise ValueError(f"Invalid calibration reference: {calibration}")
    for row in tables["blobs"]:
        if row["sample_id"] not in samples:
            raise ValueError(f"Unknown sample for blob {row['blob_id']}")
    for row in tables["annotations"]:
        frame, sample = row.get("frame_id"), row.get("sample_id")
        if (frame is None and sample is None) or (frame is not None and frame not in frames) or (
            sample is not None and sample not in samples
        ):
            raise ValueError(f"Invalid annotation reference: {row['annotation_id']}")


@contextmanager
def _exclusive_writer(store: Path):
    lock = store / ".ingest.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError(f"Store is already being written: {store}") from None
    try:
        yield
    finally:
        lock.rmdir()


def _snapshot_key(dataset, paths, limit):
    # Only cache immutable archives. An extracted tree may change below its root.
    if not paths:
        return None
    inputs = []
    for path in paths:
        stat = path.stat()
        inputs.append(
            (
                str(path.resolve()),
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
        )
    module = Path(__file__)
    code = [
        module,
        module.with_name("base.py"),
        module.with_name(f"{dataset}.py"),
        module.parents[1] / "schema.py",
    ]
    key = [dataset, SCHEMA_VERSION, limit, inputs, [sha256_file(p) for p in code if p.is_file()]]
    return sha256(json.dumps(key).encode()).hexdigest()


def _snapshot_matches(store, cache, key):
    qa = store / "qa_reports.parquet"
    if not cache.is_file() or not qa.is_file() or qa.is_symlink():
        return False
    if not pq.read_schema(qa).equals(TABLE_SCHEMAS["qa_reports"], check_metadata=True):
        return False
    try:
        previous = json.loads(cache.read_bytes())
    except (ValueError, OSError):
        return False
    if not isinstance(previous, dict) or previous.get("key") != key:
        return False
    for name in INGEST_TABLES:
        path = store / f"{name}.parquet"
        if path.is_symlink() or not path.is_file() or previous.get(name) != sha256_file(path):
            return False
    return True


def ingest_snapshot(store, dataset, limit, archives, build, *, force=False):
    """Serialize writers. Reuse a verified store only for the same archive snapshot."""
    store.mkdir(parents=True, exist_ok=True)
    with _exclusive_writer(store):
        key = _snapshot_key(dataset, archives, limit)
        cache = store / ".ingest.cache"
        if key and not force and _snapshot_matches(store, cache, key):
            return
        tables = build()
        if key != _snapshot_key(dataset, archives, limit):
            raise RuntimeError("Source changed during ingest")
        _publish(store, dataset, tables)
        if key:
            hashes = {name: sha256_file(store / f"{name}.parquet") for name in INGEST_TABLES}
            with TemporaryDirectory(dir=store) as staging:
                staged = Path(staging) / cache.name
                staged.write_text(json.dumps({"key": key, **hashes}))
                staged.replace(cache)


def _publish(store: Path, dataset: str, tables: dict[str, list[dict]]) -> None:
    """Stage complete files and restore previous tables if any replacement fails."""
    if not tables["frames"] or not tables["sensor_samples"]:
        raise ValueError(f"No {dataset} frames or sensor samples")
    _check_links(dataset, tables)
    with TemporaryDirectory(dir=store) as staging:
        temp = Path(staging)
        for name in INGEST_TABLES:
            _write(temp / f"{name}.parquet", name, tables[name])

        qa = store / "qa_reports.parquet"
        if not qa.exists():
            _write(temp / qa.name, "qa_reports", [])
        for name, schema in TABLE_SCHEMAS.items():
            path = store / f"{name}.parquet"
            if not path.exists():
                continue
            if path.is_symlink() or not pq.read_schema(path).equals(schema, check_metadata=True):
                raise ValueError(f"Incompatible table: {path}")
            if name == "frames":
                existing = pq.read_table(path, columns=["dataset"])
                if set(existing["dataset"].unique().to_pylist()) - {dataset}:
                    raise ValueError("Use a separate store_dir per dataset")
            if name == "blobs":
                parents = pq.read_table(path, columns=["derived_from_blob_id"]).column(0)
                if len(parents) > parents.null_count:
                    raise ValueError("Store contains derived blobs. Choose another store_dir.")
            if name != "qa_reports":
                (temp / f"{name}.bak").hardlink_to(path)

        replaced = []
        try:
            for source in sorted(temp.glob("*.parquet")):
                destination = store / source.name
                source.replace(destination)
                replaced.append(destination)
        except BaseException:
            for path in reversed(replaced):
                backup = temp / f"{path.stem}.bak"
                if backup.exists():
                    backup.replace(path)
                else:
                    path.unlink()
            raise
