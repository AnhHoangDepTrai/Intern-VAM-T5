"""Kiểm thử benchmark trên kho giả có ảnh và LiDAR thật sự đọc được."""

import csv
import sys
from hashlib import sha256
from pathlib import Path

import cv2
import pyarrow.parquet as pq
import pytest
import yaml

from src.benchmark import COLUMNS, load_config, main, measure
from tests.test_codecs import lidar_bytes, smooth_image
from tests.test_qa import _build_valid_store, _write_table


@pytest.fixture
def config(tmp_path):
    """Kho một LiDAR, một ảnh PNG xám. Trả cấu hình để từng test chỉnh thêm."""
    store_dir, raw_root = _build_valid_store(tmp_path)
    payloads = {
        "kitti_f32x4": lidar_bytes(),
        "png": cv2.imencode(".png", smooth_image(gray=True))[1].tobytes(),
    }
    blobs = pq.read_table(store_dir / "blobs.parquet").to_pylist()
    for row in blobs:
        data = payloads[row["encoding"]]
        (raw_root / row["storage_ref"]["relative_path"]).write_bytes(data)
        row.update(sha256=sha256(data).hexdigest(), raw_bytes=len(data))
    _write_table(store_dir, "blobs", blobs)
    streams = {r["sample_id"]: r["stream_id"] for r in pq.read_table(store_dir / "sensor_samples.parquet").to_pylist()}
    stream = {row["encoding"]: streams[row["sample_id"]] for row in blobs}
    return {
        "warmup_runs": 1,
        "repeat_runs": 3,
        "samples_per_stream": 20,
        "max_error_cm": 2.0,
        "datasets": {
            "kitti": {
                "store": str(store_dir),
                "raw_root": str(raw_root),
                "scene_id": "s1",
                "lidar": [stream["kitti_f32x4"]],
                "camera": [stream["png"]],
            }
        },
        "profiles": {
            "lidar": [{"name": "zstd_l3", "codec": "zstd", "params": {"level": 3}}],
            "camera": [{"name": "webp_lossless", "codec": "webp_lossless"}],
        },
    }


def run(tmp_path, config):
    config_path, out = tmp_path / "benchmark.yaml", tmp_path / "out" / "result.csv"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    code = main(["--config", str(config_path), "--out", str(out)])
    with out.open(encoding="utf-8", newline="") as file:
        return code, {row["profile"]: row for row in csv.DictReader(file)}


def test_benchmark_csv_columns(tmp_path, config):
    code, rows = run(tmp_path, config)
    assert code == 0
    assert set(rows) == {"zstd_l3", "webp_lossless"}
    for row in rows.values():
        assert list(row) == COLUMNS
        assert (row["status"], row["lossless"], row["exact_match"]) == ("PASS", "True", "True")
        assert float(row["encode_ms_median"]) > 0
        assert float(row["decode_ms_p95"]) >= float(row["decode_ms_median"])
        assert row["python"] and row["os"] and row["cpu"]
    camera = rows["webp_lossless"]
    # Ảnh nguồn đã nén, nên tiết kiệm phải tính theo file gốc chứ không theo ảnh đã giải nén.
    assert int(camera["decoded_raw_bytes"]) == 61 * 97
    source, stored = int(camera["source_disk_bytes"]), int(camera["comp_bytes"])
    assert source != 61 * 97
    assert float(camera["saving_pct"]) == pytest.approx(100 * (1 - stored / source), abs=0.01)
    assert (camera["psnr_db"], rows["zstd_l3"]["max_error_cm"]) == ("inf", "0.0")


def test_benchmark_failure_is_reported(tmp_path, config):
    config["profiles"]["lidar"].insert(0, {"name": "broken", "codec": "zstd", "params": {"level": 99}})
    config["profiles"]["lidar"].append({"name": "missing", "codec": "abc"})
    code, rows = run(tmp_path, config)
    assert code == 1
    assert rows["broken"]["status"] == rows["missing"]["status"] == "FAIL"
    assert "abc" in rows["missing"]["reason"]
    assert rows["zstd_l3"]["status"] == rows["webp_lossless"]["status"] == "PASS"


def measure_lidar(config, codec):
    stream = config["datasets"]["kitti"]["lidar"][0]
    return measure(config, "kitti", "lidar", stream, {"name": codec, "codec": codec})


@pytest.mark.parametrize(("limit", "status"), [(2.0, "PASS"), (0.1, "FAIL")])
def test_lossy_lidar_checked_against_limit(config, limit, status):
    config["max_error_cm"] = limit
    row = measure_lidar(config, "kedec")
    assert (row["status"], row["lossless"], row["exact_match"]) == (status, False, False)
    assert 0 < row["rmse_cm"] < row["max_error_cm"]
    assert 0.1 < row["max_error_cm"] <= 2


def test_missing_package_is_not_run(config, monkeypatch):
    monkeypatch.setitem(sys.modules, "py123d.common.io.lidar.kedec_lidar_io", None)
    row = measure_lidar(config, "kedec")
    assert row["status"] == "NOT RUN"
    assert "py123d" in row["reason"]
    assert row["comp_bytes"] == ""


def test_damaged_source_fails(config):
    dataset = config["datasets"]["kitti"]
    row = next(
        r for r in pq.read_table(f"{dataset['store']}/blobs.parquet").to_pylist() if r["encoding"] == "kitti_f32x4"
    )
    with open(f"{dataset['raw_root']}/{row['storage_ref']['relative_path']}", "ab") as file:
        file.write(bytes(16))
    result = measure_lidar(config, "zstd")
    assert result["status"] == "FAIL"
    assert "SHA-256" in result["reason"]


def test_repository_config_uses_known_codecs():
    from src.codecs.registry import get_codec

    config = load_config(Path(__file__).parents[1] / "configs" / "benchmark.yaml")
    assert set(config["datasets"]) == {"kitti", "nuscenes"}
    names = {p["name"]: p["codec"] for group in config["profiles"].values() for p in group}
    assert {"raw", "zstd_l3", "kedec_default", "png_l3", "webp_lossless", "webp_q75", "jpeg_q90"} <= set(names)
    for codec in names.values():
        get_codec(codec)
