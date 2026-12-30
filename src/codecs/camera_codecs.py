"""[TV2] Codec ảnh camera (PNG, JPEG, WebP) và hàm đo nhanh trong RAM."""

import time
from typing import ClassVar

import cv2
import numpy as np

from src.codecs.base import BaseCodec


def decode_image(data: bytes | np.ndarray, *, gray: bool = False) -> np.ndarray:
    """Đọc ảnh, giữ nguyên số kênh và số bit. gray=True trả lại ảnh xám đã lưu bằng WebP."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if len(data) else None
    if image is None:
        raise ValueError("Không đọc được ảnh, dữ liệu hỏng hoặc sai định dạng.")
    if gray and image.ndim == 3:
        # WebP không có ảnh một kênh nên OpenCV trả ba kênh giống nhau.
        image = image[..., 0].copy()
    return image


class _ImageCodec(BaseCodec):
    """Payload là ảnh BGR hoặc ảnh xám. Nhận cả byte của file ảnh gốc."""

    flags: tuple[int, ...] = ()
    param: str | None = None  # Tên tham số người dùng chỉnh được.
    allowed = range(0)
    dtypes = ("uint8",)

    def _prepare(self, payload):
        image = payload if isinstance(payload, np.ndarray) else decode_image(payload)
        if not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
            raise ValueError(f"Chỉ hỗ trợ ảnh xám hoặc ảnh 3 kênh, nhận {image.shape}")
        if image.dtype.name not in self.dtypes:
            raise ValueError(f"{self.name} không giữ được kiểu {image.dtype}")
        return image

    def _compress(self, payload, params, meta):
        flags = list(self.flags)
        if self.param:
            value = params[self.param]
            if value not in self.allowed:
                raise ValueError(
                    f"{self.param} của {self.name} phải từ {self.allowed[0]} đến {self.allowed[-1]}: {value!r}"
                )
            flags.append(int(value))
        try:
            ok, encoded = cv2.imencode(f".{self.extension}", payload, flags)
        except cv2.error as error:
            raise RuntimeError(f"Không nén được {meta['blob_id']} bằng {self.name}") from error
        if not ok:
            raise RuntimeError(f"Không nén được {meta['blob_id']} bằng {self.name}")
        return encoded.tobytes()

    def _decompress(self, encoded, params, meta):
        image = decode_image(encoded, gray=len(params["shape"]) == 2)
        if list(image.shape) != params["shape"] or image.dtype.name != params["dtype"]:
            raise ValueError(f"Ảnh giải nén sai kích thước hoặc kiểu: {meta['blob_id']}")
        return image


class PngCodec(_ImageCodec):
    name = extension = encoding = "png"
    is_lossless = True
    default_params: ClassVar[dict] = {"compression": 3}
    flags = (cv2.IMWRITE_PNG_COMPRESSION,)
    param = "compression"
    allowed = range(10)
    dtypes = ("uint8", "uint16")


class JpegCodec(_ImageCodec):
    name = encoding = "jpeg"
    extension = "jpg"
    is_lossless = False
    default_params: ClassVar[dict] = {"quality": 90}
    flags = (cv2.IMWRITE_JPEG_QUALITY,)
    param = "quality"
    allowed = range(1, 101)


class WebpLosslessCodec(_ImageCodec):
    name = "webp_lossless"
    extension = encoding = "webp"
    is_lossless = True
    # OpenCV chuyển sang chế độ không mất dữ liệu khi chất lượng lớn hơn 100.
    flags = (cv2.IMWRITE_WEBP_QUALITY, 101)


class WebpLossyCodec(_ImageCodec):
    name = "webp_lossy"
    extension = encoding = "webp"
    is_lossless = False
    default_params: ClassVar[dict] = {"quality": 90}
    flags = (cv2.IMWRITE_WEBP_QUALITY,)
    param = "quality"
    allowed = range(1, 101)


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
    decoded = decode_image(buf, gray=image_bgr.ndim == 2)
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
