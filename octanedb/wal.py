"""
Write-ahead log (WAL) for OctaneDB persistent databases.

Every change is appended to the log (and fsync'ed by default) before the call
returns, so a crash or ``kill -9`` loses nothing that was acknowledged. On open,
the log is replayed on top of the last snapshot. A torn record at the end of
the file (crash in the middle of an append) is detected by its CRC32 and
discarded instead of corrupting the database.

Record framing: ``<u32 payload length><u32 crc32(payload)><msgpack payload>``.
"""

import logging
import os
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import msgpack
import numpy as np

logger = logging.getLogger(__name__)

WAL_MAGIC = b"OCTWAL01"
_HEADER = struct.Struct("<II")
MAX_RECORD_BYTES = 1 << 31


def pack_array(arr: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    """Encode a NumPy array for msgpack."""
    if arr is None:
        return None
    arr = np.ascontiguousarray(arr)
    return {"dtype": arr.dtype.str, "shape": list(arr.shape), "data": arr.tobytes()}


def unpack_array(obj: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    if obj is None:
        return None
    return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(obj["shape"]).copy()


def _fsync_dir(path: Path) -> None:
    if os.name != "posix":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def read_wal(path: Union[str, Path]) -> Tuple[List[Dict[str, Any]], int, bool]:
    """
    Read every valid record.

    Returns ``(records, valid_bytes, clean)``. ``clean`` is False when trailing
    bytes were torn or corrupt; ``valid_bytes`` is where the good data ends.
    """
    path = Path(path)
    if not path.exists():
        return [], 0, True
    with open(path, "rb") as fh:
        data = fh.read()
    if not data:
        return [], 0, True
    if not data.startswith(WAL_MAGIC):
        if len(data) < len(WAL_MAGIC) and WAL_MAGIC.startswith(data):
            return [], 0, False
        raise ValueError(f"{path} is not an OctaneDB write-ahead log")
    records: List[Dict[str, Any]] = []
    pos = len(WAL_MAGIC)
    while pos < len(data):
        if pos + _HEADER.size > len(data):
            return records, pos, False
        length, crc = _HEADER.unpack_from(data, pos)
        start = pos + _HEADER.size
        end = start + length
        if end > len(data):
            return records, pos, False
        payload = data[start:end]
        if zlib.crc32(payload) & 0xFFFFFFFF != crc:
            return records, pos, False
        try:
            records.append(msgpack.unpackb(payload, raw=False, strict_map_key=False))
        except Exception:
            return records, pos, False
        pos = end
    return records, pos, True


class WriteAheadLog:
    """Append-only, checksummed operation log."""

    def __init__(self, path: Union[str, Path], fsync: bool = True):
        self.path = Path(path)
        self.fsync = fsync
        self._fh = None
        self.records_written = 0
        self._open()

    def _open(self) -> None:
        exists = self.path.exists() and self.path.stat().st_size > 0
        self._fh = open(self.path, "ab")
        if not exists:
            self._fh.write(WAL_MAGIC)
            self._sync()
            _fsync_dir(self.path.parent)

    def _sync(self) -> None:
        self._fh.flush()
        if self.fsync:
            os.fsync(self._fh.fileno())

    @property
    def size(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0

    @property
    def closed(self) -> bool:
        return self._fh is None or self._fh.closed

    def append(self, record: Dict[str, Any]) -> None:
        """Durably append one record."""
        if self.closed:
            raise RuntimeError("write-ahead log is closed")
        payload = msgpack.packb(record, use_bin_type=True)
        if len(payload) >= MAX_RECORD_BYTES:
            raise ValueError("Single write is too large for the write-ahead log; split the batch")
        start = self._fh.tell()
        try:
            header = _HEADER.pack(len(payload), zlib.crc32(payload) & 0xFFFFFFFF)
            if self._fh.write(header) != len(header) or self._fh.write(payload) != len(payload):
                raise OSError("Short write to the write-ahead log")
            self._sync()
        except BaseException:
            # A failed sync can leave even a complete record on disk. Remove the
            # entire failed append before accepting more writes, or stay closed.
            fh, self._fh = self._fh, None
            try:
                fh.close()
            finally:
                self.truncate_to(self.path, start)
            self._open()
            raise
        self.records_written += 1

    def reset(self) -> None:
        """Empty the log after a successful checkpoint."""
        if self._fh is not None:
            self._fh.close()
        with open(self.path, "wb") as fh:
            fh.write(WAL_MAGIC)
            fh.flush()
            os.fsync(fh.fileno())
        self._fh = open(self.path, "ab")
        self.records_written = 0

    def close(self) -> None:
        if not self.closed:
            try:
                self._sync()
            finally:
                self._fh.close()
                self._fh = None

    @staticmethod
    def truncate_to(path: Union[str, Path], valid_bytes: int) -> None:
        """Cut off a torn tail so new records follow valid ones."""
        path = Path(path)
        with open(path, "r+b") as fh:
            if valid_bytes < len(WAL_MAGIC):
                fh.seek(0)
                fh.write(WAL_MAGIC)
                valid_bytes = len(WAL_MAGIC)
            fh.truncate(valid_bytes)
            fh.flush()
            os.fsync(fh.fileno())

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        records, _, _ = read_wal(self.path)
        return iter(records)
