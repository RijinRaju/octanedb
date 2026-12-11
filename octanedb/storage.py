"""
Snapshot storage for OctaneDB.

A database on disk is a directory holding:

* ``octanedb.h5``  - the latest snapshot (HDF5, format version 2)
* ``octanedb.wal`` - changes made since that snapshot (see :mod:`octanedb.wal`)
* ``.octanedb.lock`` - held by the process that has the database open for writing

Snapshots are written to a temporary file, fsync'ed and atomically renamed
over the previous one, so a crash during a save can never leave a truncated or
half-written database. Every dataset carries a Fletcher-32 checksum, and HNSW
graphs are stored with the data so reopening does not rebuild the index.

Format version 1 files (OctaneDB <= 1.0.x) are read transparently and upgraded
on the next save; ``octanedb migrate`` does this explicitly.
"""

import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import h5py
import msgpack
import numpy as np

from ._version import __version__
from .wal import _fsync_dir, read_wal

logger = logging.getLogger(__name__)

FORMAT_NAME = "octanedb"
FORMAT_VERSION = 2
SNAPSHOT_NAME = "octanedb.h5"
WAL_NAME = "octanedb.wal"
LOCK_NAME = ".octanedb.lock"
_FILE_SUFFIXES = (".h5", ".hdf5", ".octane", ".octanedb")


class CorruptDatabaseError(RuntimeError):
    """Raised when a snapshot cannot be read or fails its checksums."""


class StoragePaths:
    """Locations of the files that make up one database."""

    def __init__(self, storage_path: Union[str, Path]):
        path = Path(storage_path).expanduser()
        if path.suffix.lower() in _FILE_SUFFIXES and not path.is_dir():
            self.root = path.parent
            self.snapshot = path
            self.wal = path.with_name(path.name + ".wal")
            self.lock = path.with_name(path.name + ".lock")
        else:
            self.root = path
            self.snapshot = path / SNAPSHOT_NAME
            self.wal = path / WAL_NAME
            self.lock = path / LOCK_NAME

    def __repr__(self) -> str:
        return f"StoragePaths(snapshot={str(self.snapshot)!r})"


# --------------------------------------------------------------------------- #
# Encoding helpers
# --------------------------------------------------------------------------- #


def _pack(obj: Any) -> np.ndarray:
    return np.frombuffer(msgpack.packb(obj, use_bin_type=True), dtype=np.uint8)


def _unpack(dataset: Any) -> Any:
    raw = np.asarray(dataset[()]).tobytes()
    return msgpack.unpackb(raw, raw=False, strict_map_key=False)


def _write_dataset(group: h5py.Group, name: str, data: Any, compression: Optional[str],
                   compression_opts: Optional[int]) -> None:
    arr = np.asarray(data)
    if arr.size == 0:
        group.create_dataset(name, data=arr)
        return
    kwargs: Dict[str, Any] = {"fletcher32": True, "chunks": True}
    if compression:
        kwargs["compression"] = compression
        if compression == "gzip" and compression_opts is not None:
            kwargs["compression_opts"] = compression_opts
    group.create_dataset(name, data=arr, **kwargs)


def _fsync_file(path: Path) -> None:
    with open(path, "r+b") as fh:
        os.fsync(fh.fileno())


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def write_snapshot(states: Dict[str, Dict[str, Any]], path: Union[str, Path],
                   compression: Optional[str] = "gzip", compression_opts: Optional[int] = 4,
                   database_metadata: Optional[Dict[str, Any]] = None) -> Path:
    """
    Atomically write collection states to ``path``.

    The previous file stays intact until the new one is complete and synced.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    start = time.time()
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs["format"] = FORMAT_NAME
            f.attrs["format_version"] = FORMAT_VERSION
            f.attrs["library_version"] = __version__
            f.attrs["saved_at"] = time.time()
            f.attrs["database_metadata"] = json.dumps(database_metadata or {})
            root = f.create_group("collections")
            for name, state in states.items():
                group = root.create_group(name)
                group.attrs["config"] = json.dumps(state["config"])
                for key in ("ids", "metadatas", "documents", "stats"):
                    _write_dataset(group, key, _pack(state.get(key)), compression, compression_opts)
                if state.get("store") is not None:
                    store_group = group.create_group("store")
                    for key, arr in state["store"].items():
                        _write_dataset(store_group, key, arr, compression, compression_opts)
                if state.get("graph"):
                    graph_group = group.create_group("graph")
                    for key, value in state["graph"].items():
                        if isinstance(value, np.ndarray):
                            _write_dataset(graph_group, key, value, compression, compression_opts)
                        else:
                            graph_group.attrs[key] = value
        _fsync_file(tmp)
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    logger.info("Snapshot written to %s in %.3fs", path, time.time() - start)
    return path


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def _read_collection_v2(group: h5py.Group) -> Dict[str, Any]:
    state: Dict[str, Any] = {"config": json.loads(group.attrs["config"])}
    for key in ("ids", "metadatas", "documents", "stats"):
        state[key] = _unpack(group[key]) if key in group else None
    state["store"] = None
    if "store" in group:
        state["store"] = {key: np.asarray(group["store"][key][()]) for key in group["store"]}
    state["graph"] = None
    if "graph" in group:
        graph_group = group["graph"]
        graph: Dict[str, Any] = {}
        for key, value in graph_group.attrs.items():
            graph[key] = value.item() if isinstance(value, np.generic) else value
            if isinstance(graph[key], bytes):
                graph[key] = graph[key].decode()
        for key in graph_group:
            graph[key] = np.asarray(graph_group[key][()])
        state["graph"] = graph
    return state


def _read_v1(f: h5py.File) -> Dict[str, Dict[str, Any]]:
    """Read a format-1 file written by OctaneDB <= 1.0.x."""
    from .index import VectorStore

    extra: Dict[str, Any] = {}
    if "collection_metadata" in f:
        try:
            extra = _unpack(f["collection_metadata"])
        except Exception:
            extra = {}
    states: Dict[str, Dict[str, Any]] = {}
    for name, group in f.items():
        if not isinstance(group, h5py.Group) or "dimension" not in group.attrs:
            continue
        dimension = int(group.attrs["dimension"])
        metric = str(group.attrs.get("distance_metric", "cosine"))
        meta = extra.get(name, {}) if isinstance(extra, dict) else {}
        config = {
            "name": name,
            "dimension": dimension,
            "index_type": str(group.attrs.get("index_type", "hnsw")),
            "m": int(meta.get("m", 16)),
            "ef_construction": int(meta.get("ef_construction", 200)),
            "ef_search": int(meta.get("ef_search", 100)),
            "max_elements": int(meta.get("max_elements", 1000000)),
            "distance_metric": metric,
        }
        store = VectorStore(dimension, metric)
        ids: List[Any] = []
        if "vectors" in group and "vector_ids" in group:
            vectors = np.asarray(group["vectors"][()], dtype=np.float32)
            raw_ids = group["vector_ids"][()]
            ids = [x.decode() if isinstance(x, bytes) else (int(x) if isinstance(x, np.integer) else x)
                   for x in np.asarray(raw_ids).tolist()]
            if len(vectors):
                store.append(vectors)
        metadata_map: Dict[str, Any] = {}
        if "metadata" in group:
            metadata_map = msgpack.unpackb(np.asarray(group["metadata"][()]).tobytes(), raw=False,
                                           strict_map_key=False)
        metadatas = [metadata_map.get(str(i), metadata_map.get(i, {})) or {} for i in ids]
        int_ids = [i for i in ids if isinstance(i, int)]
        config["next_id"] = (max(int_ids) + 1) if int_ids else 0
        states[name] = {
            "config": config,
            "store": store.state(),
            "ids": ids,
            "metadatas": metadatas,
            "documents": [None] * len(ids),
            "graph": None,
            "stats": {},
        }
    return states


def read_snapshot(path: Union[str, Path], salvage: bool = False
                  ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Read a snapshot. Returns ``(collection_states, info)``.

    With ``salvage=True`` unreadable collections are skipped and listed in
    ``info["errors"]`` instead of raising.
    """
    path = Path(path)
    info: Dict[str, Any] = {"path": str(path), "errors": []}
    try:
        f = h5py.File(path, "r")
    except Exception as exc:
        raise CorruptDatabaseError(
            f"Cannot open database snapshot {path}: {exc}. Run `octanedb verify {path.parent}` "
            f"or `octanedb repair {path.parent}`."
        ) from exc
    with f:
        fmt = f.attrs.get("format")
        if isinstance(fmt, bytes):
            fmt = fmt.decode()
        if fmt != FORMAT_NAME:
            info["format_version"] = 1
            try:
                return _read_v1(f), info
            except Exception as exc:
                raise CorruptDatabaseError(f"Cannot read legacy snapshot {path}: {exc}") from exc
        version = int(f.attrs.get("format_version", 0))
        info["format_version"] = version
        info["library_version"] = f.attrs.get("library_version")
        info["saved_at"] = float(f.attrs.get("saved_at", 0.0))
        try:
            info["database_metadata"] = json.loads(f.attrs.get("database_metadata", "{}"))
        except Exception:
            info["database_metadata"] = {}
        if version > FORMAT_VERSION:
            raise CorruptDatabaseError(
                f"{path} was written by a newer OctaneDB (format {version}); upgrade octanedb to read it"
            )
        states: Dict[str, Dict[str, Any]] = {}
        groups = f["collections"] if "collections" in f else {}
        for name in list(groups):
            try:
                states[name] = _read_collection_v2(groups[name])
            except Exception as exc:
                message = f"collection '{name}': {exc}"
                if not salvage:
                    raise CorruptDatabaseError(
                        f"Snapshot {path} is damaged ({message}). Run `octanedb repair {path.parent}`."
                    ) from exc
                info["errors"].append(message)
        return states, info


# --------------------------------------------------------------------------- #
# Verify / repair
# --------------------------------------------------------------------------- #


def verify_database(storage_path: Union[str, Path], check_graph: bool = True) -> Dict[str, Any]:
    """
    Check a database's snapshot checksums, internal consistency and WAL.

    Returns a report with ``ok`` set to False if anything is wrong.
    """
    from .collection import Collection

    paths = StoragePaths(storage_path)
    report: Dict[str, Any] = {"ok": True, "path": str(paths.snapshot), "errors": [],
                              "warnings": [], "collections": {}}
    if paths.snapshot.exists():
        try:
            states, info = read_snapshot(paths.snapshot, salvage=True)
            report["format_version"] = info.get("format_version")
            report["errors"].extend(info["errors"])
            if info.get("format_version") == 1:
                report["warnings"].append("Snapshot uses legacy format 1; run `octanedb migrate`")
        except CorruptDatabaseError as exc:
            states = {}
            report["errors"].append(str(exc))
        for name, state in states.items():
            entry: Dict[str, Any] = {}
            try:
                collection = Collection.from_state(state, enable_text_embeddings=False)
                entry["records"] = collection.count()
                entry["deleted_slots"] = collection._store.deleted_count if collection._store else 0
                entry["dimension"] = collection.dimension
                entry["documents"] = len(collection.list_documents())
                if state.get("graph"):
                    entry["index"] = "ok" if collection._graph is not None else "will be rebuilt"
                    if collection._graph is None:
                        report["warnings"].append(f"collection '{name}': index will be rebuilt on use")
                else:
                    entry["index"] = "not built"
                collection._release()
            except Exception as exc:
                entry["error"] = str(exc)
                report["errors"].append(f"collection '{name}': {exc}")
            report["collections"][name] = entry
    else:
        report["warnings"].append("No snapshot yet (only a write-ahead log, or an empty database)")

    if paths.wal.exists():
        try:
            records, valid, clean = read_wal(paths.wal)
            report["wal"] = {"records": len(records), "bytes": paths.wal.stat().st_size,
                             "clean": clean}
            if not clean:
                report["warnings"].append(
                    f"Write-ahead log has a torn tail after byte {valid}; it is discarded on open"
                )
        except Exception as exc:
            report["errors"].append(f"write-ahead log: {exc}")
    report["ok"] = not report["errors"]
    return report


def repair_database(storage_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Recover everything readable and write a fresh, consistent snapshot.

    Damaged collections are dropped (and reported), damaged indexes are
    rebuilt, and a torn write-ahead log tail is discarded. The old snapshot is
    kept next to the new one as ``*.corrupt-<timestamp>``.
    """
    from .core import OctaneDB

    paths = StoragePaths(storage_path)
    report: Dict[str, Any] = {"recovered": [], "dropped": [], "backup": None}
    states: Dict[str, Dict[str, Any]] = {}
    if paths.snapshot.exists():
        try:
            states, info = read_snapshot(paths.snapshot, salvage=True)
            report["dropped"].extend(info["errors"])
        except CorruptDatabaseError as exc:
            report["dropped"].append(f"entire snapshot: {exc}")
        backup = paths.snapshot.with_name(f"{paths.snapshot.name}.corrupt-{int(time.time())}")
        shutil.copy2(paths.snapshot, backup)
        report["backup"] = str(backup)
        write_snapshot(_validated_states(states, report), paths.snapshot)
    db = OctaneDB(storage_path=storage_path, enable_text_embeddings=False, autosave=False)
    try:
        for name in db.list_collections():
            db.get_collection(name)._build_index()
        db.save()
        report["recovered"] = db.list_collections()
    finally:
        db.close()
    return report


def _validated_states(states: Dict[str, Dict[str, Any]], report: Dict[str, Any]
                      ) -> Dict[str, Dict[str, Any]]:
    from .collection import Collection

    good = {}
    for name, state in states.items():
        try:
            collection = Collection.from_state(state, enable_text_embeddings=False)
            good[name] = collection.to_state()
            collection._release()
        except Exception as exc:
            report["dropped"].append(f"collection '{name}': {exc}")
    return good


# --------------------------------------------------------------------------- #
# Backwards-compatible manager
# --------------------------------------------------------------------------- #


class StorageManager:
    """Thin wrapper kept for code that used the 1.0 storage API."""

    def __init__(self, storage_path: Optional[Union[str, Path]] = None, enable_cache: bool = True,
                 cache_size: int = 10000, compression: Optional[str] = "gzip",
                 compression_opts: Optional[int] = 4):
        self.storage_path = Path(storage_path) if storage_path else None
        self.compression = compression
        self.compression_opts = compression_opts

    def save_database(self, collections: Any, save_path: Union[str, Path]) -> None:
        """Save a dict of collections (or an OctaneDB instance) to ``save_path``."""
        if hasattr(collections, "_collections"):
            collections = collections._collections
        states = {name: c.to_state() for name, c in collections.items()}
        write_snapshot(states, save_path, self.compression, self.compression_opts)

    def load_database(self, load_path: Union[str, Path]) -> Dict[str, Any]:
        """Load and return a dict of collections."""
        from .collection import Collection

        states, _ = read_snapshot(load_path)
        return {name: Collection.from_state(state) for name, state in states.items()}

    def load_database_metadata(self, load_path: Union[str, Path]) -> Dict[str, Any]:
        states, info = read_snapshot(load_path)
        meta = dict(info)
        meta["collections"] = {name: state["config"] for name, state in states.items()}
        return meta

    def get_storage_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {"storage_path": str(self.storage_path) if self.storage_path else None}
        if self.storage_path and self.storage_path.exists():
            files = [p for p in self.storage_path.iterdir() if p.is_file()]
            stats["total_storage_size"] = sum(p.stat().st_size for p in files)
            stats["file_count"] = len(files)
        return stats
