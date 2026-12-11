"""
Inter-process file locking so two writers can never open the same database.
"""

import os
from pathlib import Path
from typing import Optional, Union


class DatabaseLockedError(RuntimeError):
    """Raised when another process (or another open handle) is writing the database."""


class FileLock:
    """
    Exclusive, non-blocking advisory lock on a file.

    Uses ``fcntl.flock`` on POSIX and ``msvcrt.locking`` on Windows. The lock
    is tied to the open file handle, so a second ``OctaneDB`` opened on the same
    path in the same process is also refused.
    """

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self._fh: Optional[object] = None

    @property
    def locked(self) -> bool:
        return self._fh is not None

    def acquire(self) -> None:
        if self._fh is not None:
            return
        fh = open(self.path, "a+b")
        try:
            if os.name == "nt":  # pragma: no cover - Windows only
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            raise DatabaseLockedError(
                f"Database at '{self.path.parent}' is already open for writing by another "
                f"process or handle. Close it first, or open this one with read_only=True."
            ) from exc
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(str(os.getpid()).encode())
            fh.flush()
        except OSError:
            pass
        self._fh = fh

    def release(self) -> None:
        fh = self._fh
        if fh is None:
            return
        self._fh = None
        try:
            if os.name == "nt":  # pragma: no cover - Windows only
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            fh.close()

    def __enter__(self) -> "FileLock":
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
