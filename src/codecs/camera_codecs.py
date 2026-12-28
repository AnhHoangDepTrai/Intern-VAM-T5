"""[TV2] Nén/giải nén ảnh Camera (PNG, JPEG, WebP) và đo PSNR/tốc độ."""

import time

import cv2
import numpy as np


def benchmark_image_codec(image_bgr: np.ndarray, ext: str, params: list[int] | None = None) -> dict:
    """Mã hóa ảnh trong RAM bằng OpenCV (không tạo file rác trên đĩa)."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Ảnh đầu vào rỗng.")
    params = params or []

    t0 = time.perf_counter()
    ok, buf = cv2.imencode(ext, image_bgr, params)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    if not ok:
        raise RuntimeError(f"Không mã hóa được định dạng {ext}")

    t1 = time.perf_counter()
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    psnr = float("inf") if np.array_equal(image_bgr, decoded) else float(cv2.PSNR(image_bgr, decoded))
    raw_bytes = image_bgr.nbytes
    comp_bytes = len(buf)
    return {
        "codec": ext.lstrip("."),
        "raw_bytes": raw_bytes,
        "comp_bytes": comp_bytes,
        "ratio": round(raw_bytes / max(comp_bytes, 1), 3),
        "encode_ms": round(enc_ms, 3),
        "decode_ms": round(dec_ms, 3),
        "psnr": round(psnr, 2) if np.isfinite(psnr) else "inf",
    }
