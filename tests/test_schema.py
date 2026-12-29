from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.adapters.kitti import KittiAdapter
from src.adapters.nuscenes import NuScenesAdapter
from src.schema import (
    ANNOTATIONS_SCHEMA,
    FRAMES_SCHEMA,
    P0_DATASETS,
    SENSOR_SAMPLES_SCHEMA,
    SENSORS_SCHEMA,
    TABLE_SCHEMAS,
    canonical_store_dir,
    initialize_store,
)


@pytest.fixture(params=P0_DATASETS)
def store_dir(tmp_path, request):
    path = canonical_store_dir(request.param, tmp_path)
    assert path == tmp_path / "data_unified" / "tables" / request.param
    initialize_store(path)
    return path


@pytest.mark.parametrize("name", TABLE_SCHEMAS)
def test_initialize_empty_parquet_tables(store_dir, name):
    table = pq.read_table(store_dir / f"{name}.parquet")
    assert table.num_rows == 0
    assert table.schema.equals(TABLE_SCHEMAS[name], check_metadata=True)
    assert table.schema.metadata[b"schema_version"] == b"0.1"


@pytest.mark.parametrize(("table_name", "key"), [
    ("frames", "frame_id"),
    ("sensors", "calibration_id"),
    ("sensor_samples", "sample_id"),
    ("blobs", "blob_id"),
    ("annotations", "annotation_id"),
    ("qa_reports", "qa_result_id"),
])
def test_primary_key_is_required(table_name, key):
    assert not TABLE_SCHEMAS[table_name].field(key).nullable


@pytest.mark.parametrize("schema", [FRAMES_SCHEMA, SENSOR_SAMPLES_SCHEMA])
def test_time_requires_integer_nanoseconds_and_a_clock(schema):
    timestamp = schema.field("timestamp_ns")
    clock = schema.field("clock_id")
    assert timestamp.type == pa.int64()
    assert clock.type == pa.string()
    assert not timestamp.nullable
    assert not clock.nullable


@pytest.mark.parametrize(("schema", "columns"), [
    (SENSORS_SCHEMA, ["rectification_r", "projection_p"]),
    (SENSOR_SAMPLES_SCHEMA, ["frame_id", "calibration_id", "start_ns", "end_ns"]),
    (ANNOTATIONS_SCHEMA, ["mask_ref", "bbox_2d_xyxy"]),
    (TABLE_SCHEMAS["blobs"], ["payload_schema_id", "derived_from_blob_id"]),
])
def test_source_dependent_fields_allow_null(schema, columns):
    assert all(schema.field(name).nullable for name in columns)


def test_nullable_calibration_round_trip(tmp_path):
    intrinsic = [800, 0, 640, 0, 800, 360, 0, 0, 1]
    table = pa.Table.from_pylist([
        {
            "calibration_id": "kitti:rig:cam02", "sensor_id": "kitti:cam02",
            "modality": "camera", "sensor_frame": "cam02_optical", "intrinsic_k": intrinsic,
        },
        {
            "calibration_id": "kitti:rig:velo", "sensor_id": "kitti:velo",
            "modality": "lidar", "sensor_frame": "velodyne",
        },
    ], schema=SENSORS_SCHEMA)
    path = tmp_path / "sensors.parquet"
    pq.write_table(table, path)
    restored = pq.read_table(path)
    assert restored.schema.equals(SENSORS_SCHEMA, check_metadata=True)
    assert restored["intrinsic_k"].to_pylist() == [intrinsic, None]


def test_reinitializing_keeps_existing_rows_and_restores_missing_table(store_dir):
    frame = pa.Table.from_pylist([{
        "frame_id": "drive:0000",
        "dataset": store_dir.name,
        "source_version": "sample",
        "scene_id": "drive",
        "frame_index": 0,
        "timestamp_ns": 0,
        "clock_id": "drive-relative",
        "source_frame_id": "0000",
    }], schema=FRAMES_SCHEMA)
    frame_path = store_dir / "frames.parquet"
    pq.write_table(frame, frame_path)
    original = frame_path.read_bytes()
    qa_path = store_dir / "qa_reports.parquet"
    qa_path.unlink()

    initialize_store(store_dir)

    assert frame_path.read_bytes() == original
    assert pq.read_table(qa_path).num_rows == 0


def test_incompatible_store_is_rejected_before_writing(tmp_path):
    path = tmp_path / "frames.parquet"
    pq.write_table(pa.table({"frame_id": ["legacy"]}), path)
    with pytest.raises(ValueError, match="frames.parquet"):
        initialize_store(tmp_path)
    assert list(tmp_path.iterdir()) == [path]


def test_initializers_can_run_concurrently(tmp_path):
    path = canonical_store_dir("kitti", tmp_path)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(initialize_store, [path, path]))
    assert {file.stem for file in path.iterdir()} == set(TABLE_SCHEMAS)
    for file in path.iterdir():
        assert pq.read_table(file).num_rows == 0


def test_dataset_path_cannot_escape_workspace(tmp_path):
    with pytest.raises(ValueError, match="Dataset P0"):
        canonical_store_dir("../nuscenes", tmp_path)


@pytest.mark.parametrize(("adapter_cls", "dataset"), [
    (KittiAdapter, "kitti"), (NuScenesAdapter, "nuscenes"),
])
def test_adapters_use_the_same_store_dir_for_old_and_new_callers(tmp_path, adapter_cls, dataset):
    store_dir = canonical_store_dir(dataset, tmp_path)
    raw_dir = tmp_path / "data_raw"
    assert adapter_cls(raw_dir, store_dir=store_dir).store_dir == store_dir
    assert adapter_cls(raw_dir, out_dir=store_dir).out_dir == store_dir
