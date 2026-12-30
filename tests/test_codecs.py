"""Kiểm thử codec bằng dữ liệu tự tạo, không cần data_raw/."""

import json
import sys

import cv2
import numpy as np
import pytest

from src.codecs.base import CodecUnavailableError
from src.codecs.camera_codecs import benchmark_image_codec
from src.codecs.registry import get_codec
from src.schema import CORE_SCHEMAS


def lidar_bytes(columns=4, count=2000):
    """Điểm ngẫu nhiên cách cảm biến 2-80 m, cường độ và vòng theo đúng kiểu từng dataset."""
    rng = np.random.default_rng(7)
    angle, distance = rng.uniform(-np.pi, np.pi, count), rng.uniform(2, 80, count)
    points = np.zeros((count, columns), "<f4")
    points[:, 0], points[:, 1] = distance * np.cos(angle), distance * np.sin(angle)
    points[:, 2] = rng.uniform(-2, 2, count)
    intensity = rng.integers(0, 100, count)
    points[:, 3] = intensity / 100 if columns == 4 else intensity
    if columns == 5:
        points[:, 4] = np.arange(count) % 32
    return points.tobytes()


def smooth_image(gray=False):
    """Ảnh chuyển màu mịn, kích thước lẻ."""
    y, x = np.mgrid[0:61, 0:97]
    image = np.stack([x * 2, y * 4, x + y], axis=-1).astype(np.uint8)
    return image[..., 0].copy() if gray else image


def source(encoding="kitti_f32x4"):
    return {
        "dataset": "kitti",
        "blob_id": "kitti:s1:0:original",
        "sample_id": "kitti:s1:0",
        "component_key": "main",
        "encoding": encoding,
    }


CASES = [
    ("raw", lidar_bytes()),
    ("zstd", lidar_bytes()),
    ("kedec", lidar_bytes()),
    ("png", smooth_image()),
    ("jpeg", smooth_image()),
    ("webp_lossless", smooth_image()),
    ("webp_lossy", smooth_image()),
]
CASE_IDS = [name for name, _ in CASES]


@pytest.mark.parametrize(
    ("name", "params"), [("raw", None), *(("zstd", {"level": level}) for level in (1, 3, 6))]
)
def test_lossless_bytes(name, params):
    payload = lidar_bytes()
    encoded, record = get_codec(name).encode(payload, source(), params)
    assert get_codec(name).is_lossless
    assert get_codec(name).decode(encoded, record) == payload


@pytest.mark.parametrize("name", ["raw", "zstd"])
def test_array_keeps_dtype_and_shape(name):
    points = np.frombuffer(lidar_bytes(), "<f4").reshape(-1, 4)
    encoded, record = get_codec(name).encode(points, source())
    restored = get_codec(name).decode(encoded, record)
    assert restored.dtype == points.dtype
    assert restored.shape == points.shape
    assert np.array_equal(restored, points)


@pytest.mark.parametrize("name", ["raw", "zstd"])
@pytest.mark.parametrize(
    ("array", "encoding"),
    [(smooth_image(), "png"), (np.zeros((9, 4), np.float64), "kitti_f32x4"), (np.zeros((9, 5), "<f4"), "kitti_f32x4")],
)
def test_array_must_match_encoding(name, array, encoding):
    # Nếu cho qua, dòng blobs ghi encoding png nhưng byte bên trong lại là pixel thô.
    with pytest.raises(ValueError):
        get_codec(name).encode(array, source(encoding))


@pytest.mark.parametrize("gray", [False, True])
@pytest.mark.parametrize("name", ["png", "webp_lossless"])
def test_lossless_pixels(name, gray):
    image = smooth_image(gray)
    encoded, record = get_codec(name).encode(image, source("png"))
    restored = get_codec(name).decode(encoded, record)
    assert get_codec(name).is_lossless
    assert restored.shape == image.shape
    assert np.array_equal(restored, image)


@pytest.mark.parametrize("gray", [False, True])
@pytest.mark.parametrize("name", ["jpeg", "webp_lossy"])
def test_lossy_quality(name, gray):
    image = smooth_image(gray)
    encoded, record = get_codec(name).encode(image, source("png"), {"quality": 90})
    restored = get_codec(name).decode(encoded, record)
    assert not get_codec(name).is_lossless
    assert restored.shape == image.shape
    assert cv2.PSNR(image, restored) > 25


def test_image_codec_accepts_source_file_bytes():
    image = smooth_image(gray=True)
    source_file = cv2.imencode(".png", image)[1].tobytes()
    encoded, record = get_codec("webp_lossless").encode(source_file, source("png"))
    assert np.array_equal(get_codec("webp_lossless").decode(encoded, record), image)
    assert record["raw_bytes"] == image.nbytes


@pytest.mark.parametrize(("name", "payload"), CASES, ids=CASE_IDS)
def test_corrupt_rejected(name, payload):
    encoded, record = get_codec(name).encode(payload, source())
    record["sha256"] = None  # Chính codec phải phát hiện, kể cả khi không có mã băm.
    with pytest.raises(ValueError):
        get_codec(name).decode(encoded[: len(encoded) // 2], record)


@pytest.mark.parametrize(("name", "payload"), CASES, ids=CASE_IDS)
def test_sha_mismatch_rejected(name, payload):
    encoded, record = get_codec(name).encode(payload, source())
    damaged = bytearray(encoded)
    damaged[len(damaged) // 2] ^= 1
    with pytest.raises(ValueError, match="SHA-256"):
        get_codec(name).decode(bytes(damaged), record)


def test_unknown_codec():
    with pytest.raises(ValueError, match="abc"):
        get_codec("abc")


def test_wrong_codec_for_record():
    encoded, record = get_codec("raw").encode(lidar_bytes(), source())
    with pytest.raises(ValueError, match="raw"):
        get_codec("zstd").decode(encoded, record)


@pytest.mark.parametrize(("name", "payload"), CASES, ids=CASE_IDS)
def test_record_matches_schema(name, payload):
    meta = source("png" if isinstance(payload, np.ndarray) else "kitti_f32x4")
    encoded, record = get_codec(name).encode(payload, meta)
    assert set(record) == set(CORE_SCHEMAS["blobs"].names)
    assert record["derived_from_blob_id"] == meta["blob_id"]
    assert record["blob_id"].startswith(f"kitti:s1:0:main:{name}-")
    assert record["codec"] == name
    assert record["comp_bytes"] == len(encoded)
    assert record["raw_bytes"] == (payload.nbytes if isinstance(payload, np.ndarray) else len(payload))
    # Dấu ":" trong sample_id không dùng được trong tên file Windows.
    assert ":" not in record["storage_ref"]["relative_path"]
    assert record["storage_ref"]["root"] == "blobs"


def test_encoding_names_the_stored_format():
    _, lidar = get_codec("zstd").encode(lidar_bytes(), source())
    _, camera = get_codec("webp_lossy").encode(smooth_image(), source("png"))
    assert lidar["encoding"] == "kitti_f32x4"
    assert camera["encoding"] == "webp"
    assert json.loads(camera["codec_params"]) == {"quality": 90, "dtype": "uint8", "shape": [61, 97, 3]}


def test_different_params_get_different_ids():
    ids = {get_codec("zstd").encode(lidar_bytes(), source(), {"level": n})[1]["blob_id"] for n in (1, 3)}
    assert len(ids) == 2


@pytest.mark.parametrize(
    ("name", "payload", "params"),
    [
        ("zstd", b"", None),
        ("zstd", lidar_bytes(), {"levle": 3}),
        ("zstd", lidar_bytes(), {"level": 99}),
        ("webp_lossy", smooth_image(), {"quality": 101}),  # OpenCV hiểu số trên 100 là không mất dữ liệu.
        ("jpeg", smooth_image(), {"quality": 0}),
        ("png", smooth_image(), {"compression": 10}),
        ("webp_lossless", smooth_image().astype(np.uint16), None),  # OpenCV tự ép về 8 bit.
        ("png", np.zeros((4, 4, 4), np.uint8), None),
        ("png", b"not an image", None),
    ],
)
def test_bad_input_rejected(name, payload, params):
    with pytest.raises(ValueError):
        get_codec(name).encode(payload, source(), params)


@pytest.mark.parametrize("change", [{"dataset": None}, {"derived_from_blob_id": "kitti:s1:0:original"}])
def test_encode_needs_an_original_blob(change):
    with pytest.raises(ValueError):
        get_codec("raw").encode(lidar_bytes(), {**source(), **change})


@pytest.mark.parametrize(("ext", "params"), [(".png", None), (".webp", [cv2.IMWRITE_WEBP_QUALITY, 101])])
def test_benchmark_helper_handles_gray_images(ext, params):
    result = benchmark_image_codec(smooth_image(gray=True), ext, params)
    assert result["psnr"] == "inf"


@pytest.mark.parametrize(("encoding", "columns"), [("kitti_f32x4", 4), ("nuscenes_f32x5", 5)])
def test_kedec_within_2cm(encoding, columns):
    payload = lidar_bytes(columns)
    encoded, record = get_codec("kedec").encode(payload, source(encoding))
    restored = np.frombuffer(get_codec("kedec").decode(encoded, record), "<f4").reshape(-1, columns)
    points = np.frombuffer(payload, "<f4").reshape(-1, columns)
    # So từng dòng nên cũng kiểm luôn thứ tự điểm, thứ mà KEDec tự xếp lại.
    assert np.array_equal(restored[:, 3:], points[:, 3:])
    assert np.linalg.norm(restored[:, :3].astype("f8") - points[:, :3], axis=1).max() <= 0.02
    assert not get_codec("kedec").is_lossless
    assert record["encoding"] == encoding


def lidar_with(column, value):
    points = np.frombuffer(lidar_bytes(), "<f4").reshape(-1, 4).copy()
    points[5, column] = value
    return points.tobytes()


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_kedec_rejects_nan(value):
    # KEDec tự bỏ điểm NaN mà không báo, nên phải chặn từ đầu.
    with pytest.raises(ValueError, match="NaN"):
        get_codec("kedec").encode(lidar_with(0, value), source())


@pytest.mark.parametrize("value", [0.123, -0.01, 3.0])
def test_kedec_rejects_uneven_intensity(value):
    with pytest.raises(ValueError, match="ường độ"):
        get_codec("kedec").encode(lidar_with(3, value), source())


@pytest.mark.parametrize(
    ("payload", "encoding", "params"),
    [
        (lidar_bytes()[:-1], "kitti_f32x4", None),
        (lidar_bytes(), "png", None),
        (np.zeros((9, 4), np.float64), "kitti_f32x4", None),
        (lidar_bytes(), "kitti_f32x4", {"range_step_m": -1}),
    ],
)
def test_kedec_rejects_wrong_layout(payload, encoding, params):
    with pytest.raises(ValueError):
        get_codec("kedec").encode(payload, source(encoding), params)


def test_kedec_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "py123d.common.io.lidar.kedec_lidar_io", None)
    with pytest.raises(CodecUnavailableError, match="pip install --no-deps py123d"):
        get_codec("kedec").encode(lidar_bytes(), source())
    assert issubclass(CodecUnavailableError, RuntimeError)
