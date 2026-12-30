"""[TV2] Đo các codec trên dữ liệu thật theo configs/benchmark.yaml và xuất CSV vào reports/.

Mỗi dòng là một tổ hợp dataset, luồng và profile. Thời gian tính cho cả encode() và decode(),
gồm SHA-256 và metadata mà pipeline luôn phải làm. ratio và saving_pct so với file gốc trên đĩa,
vì ảnh nuScenes đã là JPEG nên so với ảnh đã giải nén sẽ cho tỷ lệ nén ảo.

psnr_gray_db đo riêng độ sáng. JPEG và WebP có mất dữ liệu lưu màu ở nửa độ phân giải, nên với
ảnh màu KITTI psnr_db chỉ khoảng 28 dB trong khi độ sáng đạt 36-42 dB.
"""

import csv
import json
import platform
import sys
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from src.codecs.base import CodecUnavailableError
from src.codecs.camera_codecs import decode_image
from src.codecs.lidar_codecs import LIDAR_LAYOUTS
from src.codecs.registry import get_codec
from src.qa.validator import _resolve_blob_path

COLUMNS = [
    "dataset", "modality", "stream", "profile", "codec", "params", "lossless", "status", "reason",
    "samples", "source_disk_bytes", "decoded_raw_bytes", "comp_bytes", "ratio", "saving_pct",
    "encode_ms_median", "encode_ms_p95", "decode_ms_median", "decode_ms_p95", "peak_ram_mb",
    "exact_match", "psnr_db", "psnr_gray_db", "max_error_cm", "rmse_cm", "cpu", "os", "python",
]  # fmt: skip


def write_benchmark_csv(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_config(path: Path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config["repeat_runs"] < 1 or config["samples_per_stream"] < 1:
        raise ValueError("repeat_runs và samples_per_stream phải từ 1 trở lên")
    return config


def _cpu() -> str:
    info = Path("/proc/cpuinfo")  # Trên Linux, platform.processor() thường trả chuỗi rỗng.
    lines = info.read_text().splitlines() if info.exists() else []
    names = [line.partition(":")[2].strip() for line in lines if line.startswith("model name")]
    return names[0] if names else platform.processor() or platform.machine()


def _peak_ram_mb() -> float | str:
    """RAM cao nhất của tiến trình, gồm cả Python và các mẫu đã nạp. Chỉ đo được trên Linux."""
    status = Path("/proc/self/status")
    if not status.exists():
        return "NOT RUN"
    line = next(line for line in status.read_text().splitlines() if line.startswith("VmHWM"))
    return round(int(line.split()[1]) / 1024, 1)


def _load_samples(config: dict, dataset: str, modality: str, stream: str) -> list[tuple]:
    """Trả (meta, payload, cỡ file gốc) của các mẫu lấy rải đều theo thời gian."""
    source = config["datasets"][dataset]
    store = Path(source["store"])
    chosen = (pc.field("scene_id") == source["scene_id"]) & (pc.field("stream_id") == stream)
    samples = pq.read_table(store / "sensor_samples.parquet", filters=chosen).to_pylist()
    times = {row["sample_id"]: row["timestamp_ns"] for row in samples}
    originals = pc.field("derived_from_blob_id").is_null() & pc.field("sample_id").isin(
        pa.array(list(times), pa.string())
    )
    blobs = pq.read_table(store / "blobs.parquet", filters=originals).to_pylist()
    if not blobs:
        raise ValueError(f"Không có mẫu nào của {stream} trong {source['scene_id']}")
    blobs.sort(key=lambda row: (times[row["sample_id"]], row["blob_id"]))
    count = min(config["samples_per_stream"], len(blobs))
    picks = np.linspace(0, len(blobs) - 1, count).round().astype(int)

    loaded = []
    for row in (blobs[i] for i in picks):
        # shortcut: chỉ đọc file rời, chuyển sang PayloadReader khi src/io có trong develop.
        if row["storage_ref"]["archive_member"]:
            raise ValueError("Chưa đọc được blob trong ZIP/TGZ, hãy giải nén rồi nhập lại dataset")
        path, error = _resolve_blob_path(
            row["storage_ref"], raw_root=Path(source["raw_root"]).resolve(), blobs_root=None
        )
        if path is None:
            raise ValueError(error)
        data = path.read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"SHA-256 không khớp: {row['blob_id']}")
        payload = decode_image(data) if modality == "camera" else data
        loaded.append(({**row, "dataset": dataset}, payload, len(data)))
    return loaded


def _noise(original: np.ndarray, restored: np.ndarray) -> float:
    """Sai số bình phương trung bình trên thang 0-1. Dùng OpenCV vì NumPy phải tạo mảng float64
    lớn hơn ảnh 8 lần, làm peak_ram_mb đo nhầm bước so sánh thay vì codec."""
    peak = float(np.iinfo(original.dtype).max)
    return cv2.norm(original, restored, cv2.NORM_L2SQR) / original.size / peak**2


def _psnr(noise: list[float]) -> float | str:
    mean = float(np.mean(noise))
    return round(-10 * float(np.log10(mean)), 2) if mean else "inf"


def _gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _compare_lidar(original: bytes, restored: bytes, encoding: str) -> np.ndarray:
    """Khoảng lệch 3D của từng điểm, tính bằng cm."""
    columns = LIDAR_LAYOUTS[encoding][0]
    before, after = (np.frombuffer(data, "<f4").reshape(-1, columns) for data in (original, restored))
    if before.shape != after.shape or not np.array_equal(before[:, 3:], after[:, 3:]):
        raise ValueError("Số điểm, cường độ hoặc số vòng khác bản gốc")
    return np.linalg.norm(after[:, :3].astype(np.float64) - before[:, :3], axis=1) * 100


def _run(codec, samples: list[tuple], modality: str, params: dict, config: dict) -> dict:
    encode_ms, decode_ms, errors, noise, gray_noise = [], [], [], [], []
    raw_size = comp_size = 0
    exact = True
    for index, (meta, payload, _) in enumerate(samples):
        for attempt in range(-config["warmup_runs"] if index == 0 else 0, config["repeat_runs"]):
            start = perf_counter()
            encoded, record = codec.encode(payload, meta, params)
            middle = perf_counter()
            restored = codec.decode(encoded, record)
            end = perf_counter()
            if attempt >= 0:
                encode_ms.append((middle - start) * 1000)
                decode_ms.append((end - middle) * 1000)
        raw_size += record["raw_bytes"]
        comp_size += record["comp_bytes"]
        same = restored == payload if modality == "lidar" else np.array_equal(restored, payload)
        exact &= same
        if modality == "camera":
            noise.append(_noise(payload, restored))
            gray_noise.append(_noise(_gray(payload), _gray(restored)))
        elif not same:
            errors.append(_compare_lidar(payload, restored, meta["encoding"]))

    disk_size = sum(size for _, _, size in samples)
    result = {
        "samples": len(samples),
        "source_disk_bytes": disk_size,
        "decoded_raw_bytes": raw_size,
        "comp_bytes": comp_size,
        "ratio": round(disk_size / comp_size, 3),
        "saving_pct": round(100 * (1 - comp_size / disk_size), 2),
        "encode_ms_median": round(float(np.median(encode_ms)), 3),
        "encode_ms_p95": round(float(np.percentile(encode_ms, 95)), 3),
        "decode_ms_median": round(float(np.median(decode_ms)), 3),
        "decode_ms_p95": round(float(np.percentile(decode_ms, 95)), 3),
        "exact_match": exact,
        "status": "PASS",
    }
    if modality == "camera":
        result.update(psnr_db=_psnr(noise), psnr_gray_db=_psnr(gray_noise))
    else:
        distance = np.concatenate(errors) if errors else np.zeros(1)
        result["max_error_cm"] = round(float(distance.max()), 3)
        result["rmse_cm"] = round(float(np.sqrt(np.mean(distance**2))), 3)
        # Viết phủ định để NaN cũng bị tính là không đạt.
        if not distance.max() <= config["max_error_cm"]:
            result.update(status="FAIL", reason=f"Lệch quá {config['max_error_cm']} cm")
    if codec.is_lossless and not exact:
        result.update(status="FAIL", reason="Codec không mất dữ liệu nhưng kết quả khác bản gốc")
    return result


def _new_row(dataset: str, modality: str, stream: str, profile: dict) -> dict:
    row = dict.fromkeys(COLUMNS, "")
    row.update(dataset=dataset, modality=modality, stream=stream, profile=profile["name"])
    row.update(codec=profile["codec"], params=json.dumps(profile.get("params") or {}))
    row.update(cpu=_cpu(), os=platform.platform(), python=platform.python_version())
    return row


def measure(config: dict, dataset: str, modality: str, stream: str, profile: dict) -> dict:
    """Đo một dòng CSV. Lỗi được ghi vào dòng đó để các dòng khác vẫn chạy."""
    row = _new_row(dataset, modality, stream, profile)
    try:
        codec = get_codec(profile["codec"])
        params = {**codec.default_params, **(profile.get("params") or {})}
        row.update(lossless=codec.is_lossless, params=json.dumps(params))
        samples = _load_samples(config, dataset, modality, stream)
        row.update(_run(codec, samples, modality, params, config))
    except CodecUnavailableError as error:
        row.update(status="NOT RUN", reason=str(error))
    except Exception as error:  # noqa: BLE001 - lỗi của một codec không được làm dừng cả bảng đo
        row.update(status="FAIL", reason=f"{type(error).__name__}: {error}")
    row["peak_ram_mb"] = _peak_ram_mb()
    return row


def run_benchmark(config: dict) -> list[dict]:
    jobs = [
        (dataset, modality, stream, profile)
        for dataset, source in config["datasets"].items()
        for modality, profiles in config["profiles"].items()
        for stream in source.get(modality, [])
        for profile in profiles
    ]
    rows = []
    for job in jobs:
        # Mỗi profile một tiến trình mới để RAM cao nhất không lẫn giữa các codec.
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            try:
                row = pool.submit(measure, config, *job).result()
            except BrokenProcessPool:
                row = {**_new_row(*job), "status": "FAIL", "reason": "Tiến trình đo bị dừng đột ngột"}
        rows.append(row)
        print(
            f"[{row['status']}] {row['dataset']} {row['stream']} {row['profile']}: "
            f"giảm {row['saving_pct']}%, nén {row['encode_ms_median']} ms, "
            f"giải nén {row['decode_ms_median']} ms {row['reason']}",
            flush=True,
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Đo codec và xuất CSV. Trả mã 1 nếu có dòng FAIL.")
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/benchmark_mvp_baseline.csv"))
    args = parser.parse_args(argv)
    rows = run_benchmark(load_config(args.config))
    write_benchmark_csv(rows, args.out)
    return 0 if rows and all(row["status"] != "FAIL" for row in rows) else 1


if __name__ == "__main__":
    # Khi chuyển hướng output, Windows dùng cp1252 và lỗi in chữ tiếng Việt sẽ làm mất kết quả đo.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
