"""[TV2] Codec LiDAR và hàm đo nhanh Zstd trong RAM."""

import time
from typing import ClassVar

import numpy as np
import zstandard as zstd

from src.codecs.base import BaseCodec


class RawCodec(BaseCodec):
    """Giữ nguyên byte, làm mốc so sánh trong benchmark."""

    name = "raw"
    is_lossless = True
    extension = "raw"

    def _compress(self, payload, params, meta):
        return payload.tobytes() if isinstance(payload, np.ndarray) else bytes(payload)

    def _decompress(self, encoded, params, meta):
        return encoded


class ZstdCodec(BaseCodec):
    name = "zstd"
    is_lossless = True
    extension = "zst"
    default_params: ClassVar[dict] = {"level": 3}

    def _compress(self, payload, params, meta):
        data = payload.tobytes() if isinstance(payload, np.ndarray) else payload
        return zstd.ZstdCompressor(level=params["level"]).compress(data)

    def _decompress(self, encoded, params, meta):
        try:
            return zstd.ZstdDecompressor().decompress(encoded)
        except zstd.ZstdError as error:
            raise ValueError(f"Dữ liệu Zstd hỏng: {meta['blob_id']}") from error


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
