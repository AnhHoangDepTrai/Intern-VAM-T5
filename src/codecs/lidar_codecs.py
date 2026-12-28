"""[TV2] Nén/giải nén point cloud LiDAR trong RAM để benchmark nhanh và nhẹ."""

import time

import zstandard as zstd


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
