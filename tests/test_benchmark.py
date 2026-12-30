"""Kiểm thử benchmark trên kho giả có ảnh và LiDAR thật sự đọc được."""

import csv
import os
import subprocess
import sys
import tracemalloc
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from src import benchmark
from src.benchmark import COLUMNS, _run, load_config, main, measure
from src.codecs.lidar_codecs import RawCodec
from src.codecs.registry import get_codec
from tests.test_codecs import lidar_bytes, smooth_image, source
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


def test_unknown_stream_has_clear_reason(config):
    config["datasets"]["kitti"]["lidar"] = ["LIDAR_TPO"]
    row = measure_lidar(config, "zstd")
    assert row["status"] == "FAIL"
    assert "Không có mẫu nào của LIDAR_TPO" in row["reason"]


class ChangedPoints(RawCodec):
    """Codec giả: cộng thêm `shift` vào một ô của điểm đầu tiên khi giải nén."""

    def __init__(self, lossless, column, shift):
        self.is_lossless, self.column, self.shift = lossless, column, shift

    def _decompress(self, encoded, params, meta):
        points = np.frombuffer(encoded, "<f4").reshape(-1, 4).copy()
        points[0, self.column] += self.shift
        return points.tobytes()


def run_lidar(codec):
    protocol = {"warmup_runs": 0, "repeat_runs": 1, "max_error_cm": 2.0}
    payload = np.zeros((100, 4), "<f4").tobytes()
    return _run(codec, [(source(), payload, len(payload))], "lidar", {}, protocol)


def test_lossless_codec_with_changed_output_fails():
    # Lệch 0.1 mm vẫn dưới ngưỡng 2 cm, nhưng codec này đã hứa không mất dữ liệu.
    result = run_lidar(ChangedPoints(lossless=True, column=0, shift=0.0001))
    assert (result["status"], result["exact_match"]) == ("FAIL", False)


def test_lidar_error_numbers():
    # Một trong 100 điểm lệch 1 cm: lớn nhất 1 cm, RMS là 1 / căn(100) = 0.1 cm.
    result = run_lidar(ChangedPoints(lossless=False, column=1, shift=0.01))
    assert result["status"] == "PASS"
    assert (result["max_error_cm"], result["rmse_cm"]) == (1.0, 0.1)


def test_changed_intensity_is_an_error():
    with pytest.raises(ValueError, match="cường độ"):
        run_lidar(ChangedPoints(lossless=False, column=3, shift=0.01))


def run_camera(codec, image, params, **protocol):
    protocol = {"warmup_runs": 0, "repeat_runs": 1, **protocol}
    return _run(get_codec(codec), [(source("png"), image, 1000)], "camera", params, protocol)


def test_psnr_matches_opencv():
    image = np.random.default_rng(3).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    result = run_camera("jpeg", image, {"quality": 50})
    encoded, record = get_codec("jpeg").encode(image, source("png"), {"quality": 50})
    restored = get_codec("jpeg").decode(encoded, record)
    gray = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (image, restored)]
    assert result["psnr_db"] == pytest.approx(cv2.PSNR(image, restored), abs=0.01)
    assert result["psnr_gray_db"] == pytest.approx(cv2.PSNR(*gray), abs=0.01)
    # JPEG và WebP lưu màu ở nửa độ phân giải nên hai số khác hẳn nhau.
    assert result["psnr_gray_db"] > result["psnr_db"] + 1


def test_timing_skips_warmup(monkeypatch):
    # Mỗi lượt gọi đồng hồ 3 lần. Lượt chạy thử mất 1000 s, ba lượt sau nén 1, 2, 3 ms.
    clock = iter([0, 1000, 2000, 0, 0.001, 0.005, 0, 0.002, 0.006, 0, 0.003, 0.007])
    monkeypatch.setattr(benchmark, "perf_counter", lambda: next(clock))
    result = run_camera("png", smooth_image(), {"compression": 1}, warmup_runs=1, repeat_runs=3)
    assert (result["encode_ms_median"], result["encode_ms_p95"]) == (2.0, 2.9)
    assert result["decode_ms_median"] == 4.0


def test_quality_check_does_not_inflate_peak_ram():
    # RAM cao nhất phải là của codec, không phải của phép tính PSNR.
    image = np.zeros((1000, 1000, 3), np.uint8)
    tracemalloc.start()
    try:
        run_camera("png", image, {"compression": 1})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 * image.nbytes


def _die(*args):
    os._exit(3)


def test_dead_worker_is_reported(config, monkeypatch):
    monkeypatch.setattr(benchmark, "measure", _die)
    config["profiles"].pop("camera")
    (row,) = benchmark.run_benchmark(config)
    assert (row["status"], row["profile"]) == ("FAIL", "zstd_l3")
    assert "dừng đột ngột" in row["reason"]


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
    config = load_config(Path(__file__).parents[1] / "configs" / "benchmark.yaml")
    assert set(config["datasets"]) == {"kitti", "nuscenes"}
    names = {p["name"]: p["codec"] for group in config["profiles"].values() for p in group}
    assert {"raw", "zstd_l3", "kedec_default", "png_l3", "webp_lossless", "webp_q75", "jpeg_q90"} <= set(names)
    for codec in names.values():
        get_codec(codec)


def test_cli_prints_vietnamese_when_redirected():
    # Trên Windows, output chuyển hướng dùng cp1252 và không in được chữ "Đ".
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}
    command = [sys.executable, "-m", "src.benchmark", "--help"]
    result = subprocess.run(command, cwd=Path(__file__).parents[1], env=env, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert "Đo codec" in result.stdout.decode("utf-8")
