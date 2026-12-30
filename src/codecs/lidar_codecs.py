"""[TV2] Codec LiDAR và hàm đo nhanh Zstd trong RAM."""

import time
from typing import ClassVar

import numpy as np
import zstandard as zstd

from src.codecs.base import BaseCodec, CodecUnavailableError

# Số cột float32 và hệ số đưa cường độ về số nguyên 0-255. KITTI lưu cường độ theo bước 0.01.
LIDAR_LAYOUTS = {"kitti_f32x4": (4, 100), "nuscenes_f32x5": (5, 1)}


class RawCodec(BaseCodec):
    """Giữ nguyên byte, làm mốc so sánh trong benchmark."""

    name = "raw"
    is_lossless = True
    extension = "raw"

    def _compress(self, payload, params, meta):
        return _to_bytes(payload, meta)

    def _decompress(self, encoded, params, meta):
        return encoded


class ZstdCodec(BaseCodec):
    name = "zstd"
    is_lossless = True
    extension = "zst"
    default_params: ClassVar[dict] = {"level": 3}

    def _compress(self, payload, params, meta):
        return zstd.ZstdCompressor(level=params["level"]).compress(_to_bytes(payload, meta))

    def _decompress(self, encoded, params, meta):
        try:
            return zstd.ZstdDecompressor().decompress(encoded)
        except zstd.ZstdError as error:
            raise ValueError(f"Dữ liệu Zstd hỏng: {meta['blob_id']}") from error


class KedecCodec(BaseCodec):
    """KEDec của py123d với tham số mặc định của tác giả. Có làm tròn tọa độ.

    Sai số tăng theo khoảng cách: dưới 2 cm tới khoảng 175 m. Cường độ, số vòng và thứ tự
    điểm trả lại đúng như gốc.
    """

    name = "kedec"
    is_lossless = False
    extension = "kedec"
    default_params: ClassVar[dict] = {"range_step_m": 0.02, "angle_step_deg": 0.008, "zstd_level": 19}

    def _compress(self, payload, params, meta):
        encode_points, _, config_class = _load_kedec()
        columns, scale = _layout(meta)
        payload = _to_bytes(payload, meta)
        if len(payload) % (4 * columns):
            raise ValueError(f"Kích thước không khớp {meta['encoding']}: {meta['blob_id']}")
        points = np.frombuffer(payload, "<f4").reshape(-1, columns)
        if not np.isfinite(points).all():
            # KEDec tự bỏ điểm NaN mà không báo, làm thiếu điểm sau khi giải nén.
            raise ValueError(f"Điểm LiDAR có NaN hoặc Inf: {meta['blob_id']}")
        # KEDec xếp lại điểm nên phải lưu kèm số thứ tự để trả về đúng thứ tự gốc.
        features = {"idx": np.arange(len(points), dtype=np.uint32)}
        features["intensity"] = np.rint(points[:, 3] * scale).clip(0, 255).astype(np.uint8)
        if columns == 5:
            features["channel"] = points[:, 4].clip(0, 255).astype(np.uint8)
        if not np.array_equal(_attributes(features, columns, scale), points[:, 3:]):
            raise ValueError(f"Cường độ hoặc số vòng không vừa 8 bit: {meta['blob_id']}")
        try:
            config = config_class(**{f"kedec_{key}": value for key, value in params.items()})
        except AssertionError as error:
            raise ValueError(f"Tham số KEDec không hợp lệ: {params}") from error
        # Điểm nằm sẵn trong hệ LiDAR: vị trí 0, quaternion đơn vị (w đứng đầu).
        poses = {0: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]}
        return encode_points(points[:, :3].copy(), features, config, poses)

    def _decompress(self, encoded, params, meta):
        _, decode_points, _ = _load_kedec()
        columns, scale = _layout(meta)
        xyz, features = decode_points(encoded)
        points = np.empty((len(xyz), columns), "<f4")
        points[features["idx"], :3] = xyz
        points[features["idx"], 3:] = _attributes(features, columns, scale)
        return points.tobytes()


def _load_kedec():
    # py123d là thư viện tùy chọn nên chỉ nạp khi dùng tới.
    try:
        from py123d.common.io.lidar.kedec_lidar_io import (
            encode_point_cloud_as_kedec_binary,
            load_point_cloud_from_kedec_binary,
        )
        from py123d.common.io.lidar.point_cloud_codec_config import (
            PointCloudCodecConfig,
        )
    except ImportError as error:
        raise CodecUnavailableError(
            "KEDec cần py123d: pip install msgpack, rồi pip install --no-deps py123d==0.8.0"
        ) from error
    return encode_point_cloud_as_kedec_binary, load_point_cloud_from_kedec_binary, PointCloudCodecConfig


def _layout(meta):
    if meta["encoding"] not in LIDAR_LAYOUTS:
        raise ValueError(f"{meta['encoding']} không phải định dạng LiDAR: {meta['blob_id']}")
    return LIDAR_LAYOUTS[meta["encoding"]]


def _to_bytes(payload, meta):
    """Mảng phải đúng bố cục mà encoding khai báo, nếu không dòng blobs sẽ mô tả sai dữ liệu."""
    if not isinstance(payload, np.ndarray):
        return bytes(payload)
    columns = _layout(meta)[0]
    if payload.dtype != np.float32 or payload.shape[1:] != (columns,):
        raise ValueError(f"Cần mảng float32 (N, {columns}): {meta['blob_id']}")
    return payload.tobytes()


def _attributes(features, columns, scale):
    """Dựng lại các cột sau x, y, z từ số nguyên 8 bit."""
    result = features["intensity"].astype(np.float64)[:, None] / scale
    if columns == 5:
        result = np.column_stack((result, features["channel"]))
    return result.astype("<f4")


def benchmark_zstd(raw_bytes: bytes, level: int = 3) -> dict:
    """Đo tỉ lệ nén, tốc độ và xác minh lossless bit-exact bằng Zstd."""
    cctx = zstd.ZstdCompressor(level=level)
    dctx = zstd.ZstdDecompressor()

    t0 = time.perf_counter()
    comp = cctx.compress(raw_bytes)
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    restored = dctx.decompress(comp)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    assert restored == raw_bytes, "Giải nén Zstd không khớp dữ liệu gốc!"
    return {
        "codec": f"zstd-l{level}",
        "raw_bytes": len(raw_bytes),
        "comp_bytes": len(comp),
        "ratio": round(len(raw_bytes) / max(len(comp), 1), 3),
        "encode_ms": round(enc_ms, 3),
        "decode_ms": round(dec_ms, 3),
    }
