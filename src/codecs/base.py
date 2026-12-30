"""Giao diện chung cho mọi codec: encode trả byte nén kèm dòng blobs, decode trả lại payload."""

import json
from abc import ABC, abstractmethod
from hashlib import sha256
from typing import ClassVar

import numpy as np

REQUIRED_META = ("dataset", "blob_id", "sample_id", "component_key", "encoding")


class CodecUnavailableError(RuntimeError):
    """Chưa cài thư viện của một codec tùy chọn. Benchmark ghi NOT RUN thay cho FAIL."""


class BaseCodec(ABC):
    """Lớp con chỉ cần nén và giải nén. Metadata và các bước kiểm tra nằm ở đây."""

    name: str
    is_lossless: bool
    extension: str
    # Định dạng của byte đã lưu. None nghĩa là giữ encoding của blob gốc.
    encoding: str | None = None
    default_params: ClassVar[dict] = {}

    def encode(
        self, payload: bytes | np.ndarray, meta: dict, params: dict | None = None
    ) -> tuple[bytes, dict]:
        """Nén payload của một blob gốc. meta là dòng blobs của blob đó, thêm khóa dataset."""
        if missing := [key for key in REQUIRED_META if not meta.get(key)]:
            raise ValueError(f"Thiếu metadata: {', '.join(missing)}")
        if meta.get("derived_from_blob_id"):
            # Nén chồng lên bản có mất dữ liệu sẽ cộng dồn sai số.
            raise ValueError(f"Chỉ nén từ blob gốc: {meta['blob_id']}")
        if unknown := (params or {}).keys() - self.default_params.keys():
            raise ValueError(f"Tham số không hỗ trợ cho {self.name}: {', '.join(sorted(unknown))}")
        params = {**self.default_params, **(params or {})}

        payload = self._prepare(payload)
        size = payload.nbytes if isinstance(payload, np.ndarray) else len(payload)
        if not size:
            raise ValueError(f"Payload rỗng: {meta['blob_id']}")
        stored = dict(params)
        if isinstance(payload, np.ndarray):
            if payload.dtype.kind not in "uif" or not payload.dtype.isnative:
                raise ValueError(f"Kiểu dữ liệu không hỗ trợ: {payload.dtype}")
            # BLOBS_SCHEMA không có cột dtype và shape nên lưu cùng tham số codec.
            stored.update(dtype=payload.dtype.name, shape=list(payload.shape))

        encoded = self._compress(payload, params, meta)
        codec_params = json.dumps(stored, sort_keys=True, separators=(",", ":"))
        digest = sha256(encoded).hexdigest()
        params_id = sha256(codec_params.encode()).hexdigest()[:8]
        return encoded, {
            "blob_id": f"{meta['sample_id']}:{meta['component_key']}:{self.name}-{params_id}",
            "sample_id": meta["sample_id"],
            "component_key": meta["component_key"],
            "encoding": self.encoding or meta["encoding"],
            "codec": self.name,
            "codec_params": codec_params,
            # sample_id có dấu ":" nên không dùng làm tên file trên Windows được.
            "storage_ref": {
                "root": "blobs",
                "relative_path": f"{meta['dataset']}/{digest}.{self.extension}",
                "archive_member": None,
                "record_index": None,
            },
            "sha256": digest,
            "payload_schema_id": meta.get("payload_schema_id"),
            "derived_from_blob_id": meta["blob_id"],
            "raw_bytes": size,
            "comp_bytes": len(encoded),
        }

    def decode(self, encoded: bytes, meta: dict) -> bytes | np.ndarray:
        """Giải nén theo dòng blobs của bản nén. Trả bytes hoặc mảng đúng như lúc encode."""
        if meta["codec"] != self.name:
            raise ValueError(f"Blob dùng codec {meta['codec']}, không phải {self.name}")
        if meta.get("sha256") and sha256(encoded).hexdigest() != meta["sha256"]:
            raise ValueError(f"SHA-256 không khớp: {meta['blob_id']}")
        params = json.loads(meta["codec_params"])
        payload = self._decompress(encoded, params, meta)
        size = payload.nbytes if isinstance(payload, np.ndarray) else len(payload)
        if size != meta["raw_bytes"]:
            raise ValueError(f"Giải nén ra {size} byte, cần {meta['raw_bytes']}: {meta['blob_id']}")
        if "shape" in params and not isinstance(payload, np.ndarray):
            payload = np.frombuffer(payload, params["dtype"]).reshape(params["shape"])
        return payload

    def _prepare(self, payload: bytes | np.ndarray) -> bytes | np.ndarray:
        return payload

    @abstractmethod
    def _compress(self, payload: bytes | np.ndarray, params: dict, meta: dict) -> bytes: ...

    @abstractmethod
    def _decompress(self, encoded: bytes, params: dict, meta: dict) -> bytes | np.ndarray: ...
