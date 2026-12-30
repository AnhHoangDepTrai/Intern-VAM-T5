"""Tra cứu codec theo tên ghi trong cột blobs.codec hoặc trong configs/benchmark.yaml."""

from src.codecs.base import BaseCodec
from src.codecs.camera_codecs import (
    JpegCodec,
    PngCodec,
    WebpLosslessCodec,
    WebpLossyCodec,
)
from src.codecs.lidar_codecs import KedecCodec, RawCodec, ZstdCodec

_CODECS = {
    codec.name: codec
    for codec in (
        RawCodec(),
        ZstdCodec(),
        KedecCodec(),
        PngCodec(),
        JpegCodec(),
        WebpLosslessCodec(),
        WebpLossyCodec(),
    )
}


def get_codec(name: str) -> BaseCodec:
    if name not in _CODECS:
        raise ValueError(f"Codec chưa đăng ký: {name!r}. Hiện có: {', '.join(_CODECS)}")
    return _CODECS[name]
