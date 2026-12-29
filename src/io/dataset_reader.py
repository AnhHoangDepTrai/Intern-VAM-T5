"""Đọc sáu bảng của một dataset, giữ riêng các quan hệ một-nhiều."""

from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from src.io.payload_reader import PayloadReader
from src.schema import TABLE_SCHEMAS
from src.utils.security import safe_resolve_path

# Parquet dùng list để lưu được NULL, do đó kiểu Arrow không ràng buộc độ dài ma trận.
_SHAPES = {
    "ego_pose_4x4": 16,
    "extrinsic_t_ego": 16,
    "intrinsic_k": 9,
    "rectification_r": 9,
    "projection_p": 12,
    "center_xyz": 3,
    "size_lwh": 3,
    "quaternion_xyzw": 4,
    "bbox_2d_xyxy": 4,
}


class DatasetReader:
    """Đọc snapshot sau ingest. Mở phiên mới khi có thêm blob hoặc kết quả QA."""

    def __init__(self, store_dir, *, raw_root=None, blobs_root=None):
        store = Path(store_dir).resolve()
        standard = store.parent.name == "tables" and store.parent.parent.name == "data_unified"
        project = store.parents[2] if standard else Path.cwd()
        self.payloads = PayloadReader(
            raw_root or project / "data_raw", blobs_root or project / "data_unified/blobs"
        )
        self._db = duckdb.connect(config={"threads": 2})
        try:
            self._load_store(store)
            self._check_links()
        except Exception:
            self.close()
            raise

    def _load_store(self, store):
        # Ingest thay lần lượt từng bảng. Không ghép mẫu cũ với calibration mới.
        lock = store / ".ingest.lock"
        if lock.exists():
            raise RuntimeError("Ingest in progress")
        paths = {name: safe_resolve_path(store, f"{name}.parquet") for name in TABLE_SCHEMAS}
        versions = {path: path.stat().st_ctime_ns for path in paths.values()}
        for name, schema in TABLE_SCHEMAS.items():
            # Đọc theo batch từ đúng file đã kiểm tra, tránh DuckDB hiểu tên file là glob.
            with pq.ParquetFile(paths[name]) as parquet:
                if not parquet.schema_arrow.equals(schema, check_metadata=True):
                    raise ValueError(f"Incompatible schema: {name}")
                batches = pa.RecordBatchReader.from_batches(schema, parquet.iter_batches())
                self._db.from_arrow(batches).create(name)

            shapes = [
                f"WHEN len({field}) != {size} THEN '{field}'"
                for field, size in _SHAPES.items()
                if field in schema.names
            ]
            if shapes:
                query = f"SELECT CASE {' '.join(shapes)} END AS invalid FROM {name} WHERE invalid IS NOT NULL LIMIT 1"
                if bad := self._db.execute(query).fetchone():
                    raise ValueError(f"Invalid shape: {name}.{bad[0]}")

            # Sáu schema v0.1 đều đặt khóa chính ở cột đầu. Khóa trùng sẽ nhân dòng khi JOIN.
            key = schema.field(0).name
            if self._db.execute(
                f"SELECT 1 FROM {name} WHERE {key} IS NULL OR trim({key})='' LIMIT 1"
            ).fetchone():
                raise ValueError(f"Empty primary key: {name}.{key}")
            try:
                self._db.execute(f"CREATE UNIQUE INDEX pk_{name} ON {name} ({key})")
            except duckdb.ConstraintException as error:
                raise ValueError(f"Duplicate primary key: {name}.{key}") from error
        if lock.exists() or any(path.stat().st_ctime_ns != stamp for path, stamp in versions.items()):
            raise RuntimeError("Store changed during read")

    def _check_links(self):
        # NULL là liên kết chưa có. ID đã ghi phải khớp đúng scene, cảm biến và thành phần.
        # QA có thể mô tả chính một ID lỗi nên vẫn cho phép đọc các kết quả đó.
        checks = {
            "sensor_samples": """
                SELECT s.sample_id FROM sensor_samples s
                LEFT JOIN frames f USING (frame_id, scene_id)
                LEFT JOIN sensors c USING (calibration_id, sensor_id)
                WHERE (s.frame_id IS NOT NULL AND f.frame_id IS NULL)
                   OR (s.calibration_id IS NOT NULL AND c.calibration_id IS NULL)
            """,
            "blobs": """
                SELECT b.blob_id FROM blobs b
                LEFT JOIN sensor_samples s USING (sample_id)
                LEFT JOIN blobs p ON b.derived_from_blob_id=p.blob_id
                    AND b.sample_id=p.sample_id AND b.component_key=p.component_key
                WHERE s.sample_id IS NULL OR (b.derived_from_blob_id IS NOT NULL
                    AND (p.blob_id IS NULL OR p.derived_from_blob_id IS NOT NULL))
            """,
            "annotations": """
                SELECT a.annotation_id FROM annotations a
                LEFT JOIN frames f ON a.frame_id=f.frame_id
                LEFT JOIN sensor_samples s ON a.sample_id=s.sample_id
                WHERE (f.frame_id IS NULL AND s.sample_id IS NULL)
                   OR (a.frame_id IS NOT NULL AND f.frame_id IS NULL)
                   OR (a.sample_id IS NOT NULL AND s.sample_id IS NULL)
                   OR a.frame_id != s.frame_id OR f.scene_id != s.scene_id
            """,
        }
        for name, sql in checks.items():
            if bad := self._db.execute(sql + " LIMIT 1").fetchone():
                raise ValueError(f"Invalid reference in {name}: {bad[0]}")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.payloads.close()
        self._db.close()

    def _rows(self, sql, params=()):
        # Cursor riêng để tra nhãn giữa vòng lặp mà không làm mất các mẫu chưa đọc.
        with self._db.cursor() as cursor:
            cursor.execute(sql, params)
            columns = [col[0] for col in cursor.description]
            while batch := cursor.fetchmany(512):
                for values in batch:
                    yield dict(zip(columns, values))

    def list_scenes(self):
        rows = self._rows(
            "SELECT scene_id FROM frames UNION SELECT scene_id FROM sensor_samples ORDER BY scene_id"
        )
        return [r["scene_id"] for r in rows]

    def iter_frames(self, scene_id):
        # Giữ thứ tự nguồn để QA phát hiện timestamp nhảy lùi và khoảng trống frame.
        return self._rows(
            "SELECT * FROM frames WHERE scene_id = ? ORDER BY frame_index, frame_id", [scene_id]
        )

    def _selection(self, scene_id, streams, version):
        filters = {
            "original": "b.derived_from_blob_id IS NULL",
            "derived": "b.derived_from_blob_id IS NOT NULL",
            "all": "TRUE",
        }
        if version not in filters:
            raise ValueError("Expected original, derived or all")
        params = [scene_id]
        where = "s.scene_id=?"
        if streams is not None:
            where += " AND s.stream_id IN (SELECT unnest(?))"
            params.append([streams] if isinstance(streams, str) else list(streams))
        # Giữ mẫu thiếu payload để QA thấy lỗi, trừ khi chỉ yêu cầu bản dẫn xuất.
        join = "JOIN" if version == "derived" else "LEFT JOIN"
        source = (
            f"FROM sensor_samples s {join} blobs b ON s.sample_id=b.sample_id AND {filters[version]}"
        )
        return source, where, params

    def iter_samples(self, scene_id, *, streams=None, version="original"):
        """Một dòng cho mỗi blob được chọn. Mẫu thiếu blob có blob_id bằng None."""
        selection = self._selection(scene_id, streams, version)
        return self._samples(*selection)

    def _samples(self, source, where, params):
        # Sweep có thể cách mốc frame nhiều ms. Giữ riêng pose và clock tại lúc thu,
        # chỉ sắp theo timestamp trong từng miền đồng hồ, không tự quy đổi sang UTC.
        return self._rows(
            f"""
            SELECT s.*, f.frame_index, f.timestamp_ns AS frame_timestamp_ns,
                   f.clock_id AS frame_clock_id, f.ego_pose_4x4 AS frame_ego_pose_4x4,
                   f.world_frame_id AS frame_world_frame_id,
                   c.* EXCLUDE (sensor_id, calibration_id), b.* EXCLUDE (sample_id)
            {source}
            LEFT JOIN frames f ON s.frame_id=f.frame_id AND s.scene_id=f.scene_id
            LEFT JOIN sensors c ON s.calibration_id=c.calibration_id AND s.sensor_id=c.sensor_id
            WHERE {where}
            ORDER BY s.clock_id, s.timestamp_ns, s.stream_id, s.sample_id, b.component_key, b.blob_id
        """,
            params,
        )

    def get_calibration(self, calibration_id):
        if calibration_id is None:
            return None
        rows = list(self._rows("SELECT * FROM sensors WHERE calibration_id=?", [calibration_id]))
        if not rows:
            raise KeyError(calibration_id)
        return rows[0]

    def get_annotations(self, frame_id=None, *, sample_id=None):
        """Theo frame gồm cả nhãn chỉ gắn với mẫu thuộc frame đó."""
        if (frame_id is None) == (sample_id is None):
            raise ValueError("Specify either frame_id or sample_id")
        if sample_id is not None:
            return list(
                self._rows(
                    "SELECT * FROM annotations WHERE sample_id=? ORDER BY annotation_id", [sample_id]
                )
            )
        return list(
            self._rows(
                """
            SELECT a.* FROM annotations a LEFT JOIN sensor_samples s USING (sample_id)
            WHERE coalesce(a.frame_id, s.frame_id)=? ORDER BY annotation_id
        """,
                [frame_id],
            )
        )

    def iter_qa_reports(self, **filters):
        """Lọc theo liên kết blob → sample → frame, giữ nguyên phạm vi gốc của kết quả."""
        # Một mẫu có nhiều nhãn và nhiều lỗi. JOIN cả hai vào iter_samples sẽ lặp payload.
        columns = {
            key: f"q.{key}" for key in ("run_id", "blob_id", "stage", "rule_id", "severity", "status")
        }
        columns.update(
            scene_id="coalesce(q.scene_id, s.scene_id, f.scene_id)",
            frame_id="coalesce(q.frame_id, s.frame_id)",
            sample_id="coalesce(q.sample_id, b.sample_id)",
            calibration_id="coalesce(q.calibration_id, s.calibration_id)",
        )
        if filters.keys() - columns.keys():
            raise ValueError("Unsupported QA filter")
        where = " AND ".join(f"{columns[key]}=?" for key in filters) or "TRUE"
        return self._rows(
            f"""
            SELECT q.* FROM qa_reports q
            LEFT JOIN blobs b ON q.blob_id=b.blob_id
            LEFT JOIN sensor_samples s ON coalesce(q.sample_id,b.sample_id)=s.sample_id
            LEFT JOIN frames f ON coalesce(q.frame_id,s.frame_id)=f.frame_id
            WHERE {where} ORDER BY q.qa_result_id
        """,
            list(filters.values()),
        )

    def read_blob(self, blob_id) -> bytes:
        rows = list(self._rows("SELECT storage_ref, sha256 FROM blobs WHERE blob_id=?", [blob_id]))
        if not rows:
            raise KeyError(blob_id)
        return self.payloads.read(rows[0]["storage_ref"], rows[0]["sha256"])

    def iter_payloads(self, scene_id, *, streams=None, version="original"):
        """Trả từng cặp (metadata, bytes) theo thứ tự của iter_samples."""
        selection = self._selection(scene_id, streams, version)
        source, where, params = selection
        # Lượt đầu chỉ lấy địa chỉ trong archive, tránh tải pose và calibration hai lần.
        refs = self._rows(
            f"""
            SELECT b.storage_ref {source}
            WHERE {where} AND b.storage_ref.archive_member IS NOT NULL
        """,
            params,
        )
        self.payloads.prepare(r["storage_ref"] for r in refs)
        for sample in self._samples(*selection):
            if sample["blob_id"] is None:
                raise FileNotFoundError(f"Missing payload for {sample['sample_id']}")
            yield sample, self.payloads.read(sample["storage_ref"], sample["sha256"])
