"""Đọc và xác minh byte lưu tại storage_ref của một blob."""

import tarfile
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from shutil import copyfileobj
from tempfile import TemporaryFile
from zipfile import ZipFile, is_zipfile

from src.adapters.store import checked_member
from src.utils.security import safe_resolve_path, sha256_file


def _relative(name):
    # Linux coi C:/... là đường dẫn tương đối nên phải kiểm tra cả ký tự ổ đĩa.
    if not isinstance(name, str) or "\x00" in name or PureWindowsPath(name).drive:
        raise ValueError("Expected a relative path")
    return checked_member(name)


class PayloadReader:
    """Mỗi worker dùng một phiên riêng. Dùng with để đóng ZIP và xóa cache TAR."""

    def __init__(self, raw_root=Path("data_raw"), blobs_root=Path("data_unified/blobs")):
        self.roots = {"raw": Path(raw_root).resolve(), "blobs": Path(blobs_root).resolve()}
        self._stack = ExitStack()
        self._zips = {}
        self._offsets = {}
        self._cache = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._stack.close()
        self._zips.clear()
        self._offsets.clear()
        self._cache = None

    def _resolve(self, ref):
        if not isinstance(ref, dict) or ref.get("root") not in ("raw", "blobs"):
            raise ValueError("Unknown storage root")
        if ref.get("record_index") is not None:
            # Trả cả container thay cho một record có thể khiến codec đọc sai dữ liệu.
            raise NotImplementedError("Record containers require a format-specific reader")
        path = safe_resolve_path(self.roots[ref["root"]], _relative(ref.get("relative_path")))
        member = ref.get("archive_member")
        return path, _relative(member) if member is not None else None

    def _is_zip(self, path):
        # Nhiều nghìn mẫu KITTI cùng dùng một ZIP, chỉ cần đọc mục lục một lần.
        if path not in self._zips:
            self._zips[path] = self._stack.enter_context(ZipFile(path)) if is_zipfile(path) else None
        return self._zips[path] is not None

    def prepare(self, refs):
        """Quét mỗi TAR/TGZ một lượt cho cả nhóm mẫu cần đọc."""
        wanted = defaultdict(set)
        for ref in refs:
            path, member = self._resolve(ref)
            if member is not None and not self._is_zip(path) and (path, member) not in self._offsets:
                wanted[path].add(member)
        for path, names in wanted.items():
            # Thứ tự trong TGZ khác thứ tự thu. Lưu các đoạn cần đọc vào một file
            # tạm ẩn danh để tránh giải nén lại từ đầu hoặc giữ cả scene trong RAM.
            if self._cache is None:
                # ExitStack giữ file mở đến hết phiên vì read() còn cần các offset này.
                self._cache = self._stack.enter_context(TemporaryFile())  # noqa: SIM115
            self._cache.seek(0, 2)
            with tarfile.open(path, "r:*") as archive:
                for entry in archive:
                    # Không tạo đường dẫn theo tên bên trong TAR và không đi theo link.
                    if not entry.isfile():
                        continue
                    name = checked_member(entry.name)
                    if name not in names:
                        continue
                    offset = self._cache.tell()
                    with archive.extractfile(entry) as stream:
                        copyfileobj(stream, self._cache, length=1024 * 1024)
                    self._offsets[path, name] = offset, entry.size
                    names.remove(name)
                    if not names:
                        break
            if names:
                raise FileNotFoundError(f"Missing archive member: {min(names)}")

    def read(self, storage_ref: dict, expected_sha256: str) -> bytes:
        """Trả byte đã kiểm tra SHA-256, giữ nguyên codec của blob dẫn xuất."""
        path, member = self._resolve(storage_ref)
        if member is None:
            # File có thể được thay thế trong lúc băm. Chỉ trả dữ liệu của cùng phiên bản.
            before = path.stat()
            digest = sha256_file(path)
            if digest != expected_sha256:
                raise ValueError(f"SHA-256 mismatch: {path.name}")
            payload = path.read_bytes()
            after = path.stat()
            if before.st_ino != after.st_ino or before.st_ctime_ns != after.st_ctime_ns:
                raise OSError("Payload changed during read")
            return payload

        if self._is_zip(path):
            try:
                payload = self._zips[path].read(member)
            except KeyError as error:
                raise FileNotFoundError(member) from error
        else:
            if (path, member) not in self._offsets:
                self.prepare([storage_ref])
            offset, size = self._offsets[path, member]
            self._cache.seek(offset)
            payload = self._cache.read(size)
        # Adapter băm từng file con sau khi mở archive, nên hash cả ZIP/TGZ sẽ sai.
        if sha256(payload).hexdigest() != expected_sha256:
            raise ValueError(f"SHA-256 mismatch: {member}")
        return payload
