"""
OctaneDB core: the database object that owns collections, storage and durability.
"""

import atexit
import logging
import os
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union


from .collection import Collection, validate_collection_name
from .embeddings import TextEmbedder
from .locking import DatabaseLockedError, FileLock
from .storage import (
    CorruptDatabaseError,
    StoragePaths,
    read_snapshot,
    verify_database,
    write_snapshot,
)
from .wal import WriteAheadLog, read_wal, unpack_array

logger = logging.getLogger(__name__)

_OPEN_DATABASES: "weakref.WeakSet[OctaneDB]" = weakref.WeakSet()

_COLLECTION_OPTIONS = (
    "dimension", "index_type", "m", "ef_construction", "ef_search", "max_elements",
    "distance_metric", "embedding_model", "enable_text_embeddings", "embedding_function",
    "embedding_options", "quantization", "backend", "brute_force_threshold",
    "auto_compact_ratio", "seed", "metadata",
)
_EMBEDDING_SHORTCUTS = ("device", "offline", "cache_folder", "embedding_backend")


def _close_all_at_exit() -> None:  # pragma: no cover - runs at interpreter exit
    for db in list(_OPEN_DATABASES):
        try:
            db.close()
        except Exception as exc:
            logger.warning("Error closing OctaneDB at exit: %s", exc)


atexit.register(_close_all_at_exit)


class OctaneDB:
    """
    OctaneDB - a lightweight, fully local vector database.

    In memory::

        db = OctaneDB(dimension=384)

    Persistent (data survives restarts; every write is logged before it returns)::

        db = OctaneDB(storage_path="./my_db", embedding_model="all-MiniLM-L6-v2")
        ...
        db.close()          # or use `with OctaneDB(...) as db:`

    Args:
        dimension: Default vector dimension for new collections. Optional when an
            embedding model is configured.
        index_type, m, ef_construction, ef_search, max_elements, distance_metric:
            Defaults for new collections.
        storage_path: Directory (or ``.h5`` file) for a persistent database.
            Existing data there is loaded automatically.
        embedding_model: Default sentence-transformers model for text.
        enable_text_embeddings: Allow text embedding.
        embedding_function: Default custom embedder ``fn(texts) -> vectors``.
        embedding_options: Model options, e.g. ``{"device": "cpu",
            "offline": True, "backend": "onnx"}``. ``device=``, ``offline=`` and
            ``cache_folder=`` may also be passed directly.
        quantization: ``None``, ``"float16"`` or ``"int8"`` storage for vectors.
        backend: HNSW backend: ``"auto"``, ``"python"`` or ``"hnswlib"``.
        brute_force_threshold: Search up to this many vectors exactly.
        read_only: Open an existing database for reading only (no lock taken,
            so it can be used while another process writes).
        wal: Log every write to a write-ahead log (persistent databases).
        fsync: fsync each WAL append (safest; set False for faster bulk loads).
        autosave: Write a snapshot when the database is closed.
        wal_checkpoint_bytes: Snapshot automatically once the WAL grows past this.
        storage_mode: Legacy option: ``"in-memory"``, ``"persistent"`` or ``"hybrid"``.
    """

    def __init__(
        self,
        dimension: Optional[int] = None,
        index_type: str = "hnsw",
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 100,
        max_elements: int = 1000000,
        distance_metric: str = "cosine",
        storage_path: Optional[Union[str, Path]] = None,
        embedding_model: Optional[str] = None,
        enable_text_embeddings: bool = True,
        *,
        embedding_function: Any = None,
        embedding_options: Optional[Dict[str, Any]] = None,
        quantization: Optional[str] = None,
        backend: str = "auto",
        brute_force_threshold: int = 10000,
        auto_compact_ratio: float = 0.5,
        read_only: bool = False,
        wal: bool = True,
        fsync: bool = True,
        autosave: bool = True,
        wal_checkpoint_bytes: int = 64 * 1024 * 1024,
        seed: Optional[int] = None,
        storage_mode: Optional[str] = None,
        **kwargs: Any,
    ):
        options = dict(embedding_options or {})
        for key in _EMBEDDING_SHORTCUTS:
            if key in kwargs:
                options["backend" if key == "embedding_backend" else key] = kwargs.pop(key)
        if kwargs:
            raise TypeError(f"Unexpected argument(s) for OctaneDB: {', '.join(sorted(kwargs))}")

        if storage_mode is not None:
            mode = storage_mode.lower().replace("_", "-")
            if mode in ("in-memory", "memory", "inmemory"):
                if storage_path is not None:
                    raise ValueError("storage_mode='in-memory' conflicts with storage_path")
            elif mode in ("persistent", "hybrid"):
                if storage_path is None:
                    raise ValueError(
                        f"storage_mode='{storage_mode}' needs storage_path; without it data "
                        "would silently live only in memory"
                    )
            else:
                raise ValueError(f"Unknown storage_mode '{storage_mode}'")

        self.dimension = int(dimension) if dimension else None
        self.index_type = index_type
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.max_elements = max_elements
        self.distance_metric = distance_metric
        self.embedding_model = embedding_model
        self.enable_text_embeddings = enable_text_embeddings
        self.embedding_options = options
        self._embedding_function = embedding_function
        self.quantization = quantization
        self.backend = backend
        self.brute_force_threshold = brute_force_threshold
        self.auto_compact_ratio = auto_compact_ratio
        self.seed = seed

        self.read_only = bool(read_only)
        self._wal_enabled = bool(wal)
        self._fsync = bool(fsync)
        self._autosave = bool(autosave)
        self.wal_checkpoint_bytes = int(wal_checkpoint_bytes)

        self._lock = threading.RLock()
        self._collections: Dict[str, Collection] = {}
        self._current_collection: Optional[Collection] = None
        self._paths: Optional[StoragePaths] = StoragePaths(storage_path) if storage_path else None
        self._storage_path = self._paths.root if self._paths else None
        self._file_lock: Optional[FileLock] = None
        self._wal: Optional[WriteAheadLog] = None
        self._dirty = False
        self._closed = False
        self._stats = {
            "collections_created": 0,
            "total_vectors": 0,
            "total_documents": 0,
            "operations_performed": 0,
        }

        if self.read_only and self._paths is None:
            raise ValueError("read_only=True needs a storage_path")
        if self._paths is not None:
            self._open_storage()
        _OPEN_DATABASES.add(self)
        logger.info("OctaneDB ready (%s)", self._paths.snapshot if self._paths else "in-memory")

    # ------------------------------------------------------------------ #
    # Opening, durability and closing
    # ------------------------------------------------------------------ #

    def _open_storage(self) -> None:
        paths = self._paths
        if self.read_only:
            if not paths.snapshot.exists() and not paths.wal.exists():
                raise FileNotFoundError(f"No OctaneDB database at {paths.root}")
        else:
            try:
                paths.root.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise PermissionError(f"Cannot create database directory {paths.root}: {exc}") from exc
            if not os.access(paths.root, os.W_OK):
                raise PermissionError(
                    f"Database directory {paths.root} is not writable. Open it with "
                    "read_only=True to read it."
                )
            self._file_lock = FileLock(paths.lock)
            self._file_lock.acquire()
        try:
            if paths.snapshot.exists():
                states, info = read_snapshot(paths.snapshot)
                for name, state in states.items():
                    self._register(self._restore_collection(state))
                if info.get("format_version") == 1:
                    logger.warning("Loaded a format-1 database; it will be upgraded on the next save")
                    self._dirty = True
            self._replay_wal()
            if self._wal_enabled and not self.read_only:
                self._wal = WriteAheadLog(paths.wal, fsync=self._fsync)
        except BaseException:
            if self._file_lock is not None:
                self._file_lock.release()
            raise

    def _replay_wal(self) -> None:
        paths = self._paths
        if not paths.wal.exists():
            return
        records, valid_bytes, clean = read_wal(paths.wal)
        # A crash after installing a snapshot but before clearing its WAL can
        # leave old-dimension puts ahead of a complete replacement. Those writes
        # are already included in the replacement and cannot be applied twice.
        replacements = {r["c"]: i for i, r in enumerate(records) if r.get("op") == "reembed"}
        for i, record in enumerate(records):
            if (i < replacements.get(record.get("c"), -1)
                    and record.get("op") not in ("create_collection", "drop_collection")):
                continue
            self._apply_record(record)
        if records:
            self._dirty = True
            logger.info("Recovered %d change(s) from the write-ahead log", len(records))
        if not clean:
            logger.warning("Discarded a torn record at the end of %s (crash during a write)", paths.wal)
            if not self.read_only:
                WriteAheadLog.truncate_to(paths.wal, valid_bytes)

    def _apply_record(self, record: Dict[str, Any]) -> None:
        op = record.get("op")
        name = record.get("c")
        if op == "create_collection":
            if name not in self._collections:
                self._register(self._restore_collection({"config": record["config"]}))
            return
        if op == "drop_collection":
            collection = self._collections.pop(name, None)
            if collection is not None:
                collection._release()
                if self._current_collection is collection:
                    self._current_collection = next(iter(self._collections.values()), None)
            return
        collection = self._collections.get(name)
        if collection is None:
            logger.warning("Write-ahead log refers to unknown collection '%s'; skipped", name)
            return
        if op == "put":
            collection._put(record["ids"], unpack_array(record.get("vectors")),
                            record.get("metadatas"), record.get("documents"),
                            mode=record.get("mode", "upsert"), log=False, strict=False)
        elif op == "delete":
            labels = [collection._id_to_label[i] for i in record["ids"] if i in collection._id_to_label]
            if labels:
                collection._delete_labels(labels, log=False)
        elif op == "clear":
            collection.clear(log=False)
        elif op in ("reset", "reembed"):
            if op == "reembed":
                state = dict(record["state"])
                state["store"] = {k: unpack_array(v) for k, v in state["store"].items()}
            else:  # Legacy reset followed by a separate put.
                state = {"config": record["config"]}
            replacement = self._restore_collection(state)
            collection._release()
            self._collections[name] = replacement
            self._wire(replacement)
            if self._current_collection is collection:
                self._current_collection = replacement
        else:
            logger.warning("Unknown write-ahead log operation %r skipped", op)

    def _restore_collection(self, state: Dict[str, Any]) -> Collection:
        state = dict(state)
        state.setdefault("store", None)
        state.setdefault("ids", [])
        state.setdefault("metadatas", [])
        state.setdefault("documents", [])
        config = state["config"]
        function = None
        if self._embedding_function is not None and not config.get("embedding_model"):
            function = self._embedding_function
        collection = Collection.from_state(state, embedding_function=function)
        collection.embedding_options.update(self.embedding_options)
        return collection

    def _wire(self, collection: Collection) -> None:
        collection._lock = self._lock
        collection._log = self._log_op
        collection._read_only = self.read_only

    def _register(self, collection: Collection) -> Collection:
        self._wire(collection)
        self._collections[collection.name] = collection
        if self._current_collection is None:
            self._current_collection = collection
        return collection

    def _log_op(self, op: Dict[str, Any], publish: Optional[Callable[[], None]] = None) -> None:
        self._dirty = True
        self._stats["operations_performed"] += 1
        if self._wal is not None:
            try:
                self._wal.append(op)
            except BaseException:
                if self._wal.closed:
                    # A failed rollback leaves the WAL tail uncertain. Only a
                    # fresh open can recover it; never checkpoint this instance.
                    self._autosave = False
                    self.close()
                raise
        if publish is not None:
            publish()  # A checkpoint below must see the newly logged collection.
        if self._wal is not None and self._autosave and self._wal.size > self.wal_checkpoint_bytes:
            self.save()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("This OctaneDB instance is closed")

    def _check_writable(self) -> None:
        self._check_open()
        if self.read_only:
            raise PermissionError("Database is open read-only")

    @property
    def is_persistent(self) -> bool:
        return self._paths is not None

    @property
    def closed(self) -> bool:
        return self._closed

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        """
        Write a snapshot.

        Without ``path`` this checkpoints a persistent database (and empties
        its write-ahead log). With ``path`` (a directory or ``.h5`` file) it
        writes a copy there; this also works for in-memory databases.
        The write is atomic: the previous file is only replaced once the new
        one is complete.
        """
        with self._lock:
            self._check_open()
            if path is None:
                if self._paths is None:
                    raise RuntimeError(
                        "This database is in memory. Pass a path (db.save('db.h5')) or open it "
                        "with storage_path=... to make it persistent."
                    )
                if self.read_only:
                    raise PermissionError("Database is open read-only")
                target = self._paths.snapshot
            else:
                target = StoragePaths(path).snapshot
            states = {name: c.to_state() for name, c in self._collections.items()}
            write_snapshot(states, target)
            own = self._paths is not None and Path(target).resolve() == self._paths.snapshot.resolve()
            if own:
                if self._wal is not None:
                    self._wal.reset()
                self._dirty = False
            return Path(target)

    checkpoint = save
    persist = save

    def close(self) -> None:
        """Checkpoint (if needed), release the lock and free memory. Idempotent."""
        with self._lock:
            if self._closed:
                return
            try:
                if (self._paths is not None and not self.read_only and self._autosave
                        and (self._dirty or not self._paths.snapshot.exists())):
                    self.save()
            finally:
                if self._wal is not None:
                    self._wal.close()
                    self._wal = None
                if self._file_lock is not None:
                    self._file_lock.release()
                    self._file_lock = None
                for collection in self._collections.values():
                    collection._release()
                self._collections.clear()
                self._current_collection = None
                self._closed = True
                _OPEN_DATABASES.discard(self)

    def __enter__(self) -> "OctaneDB":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @classmethod
    def load(cls, path: Union[str, Path], **kwargs: Any) -> "OctaneDB":
        """Open a database directory or snapshot file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Database file not found: {path}")
        return cls(storage_path=path, **kwargs)

    @classmethod
    def from_config(cls, config: Union[str, Path, Dict[str, Any]], **overrides: Any) -> "OctaneDB":
        """Create a database from a TOML/JSON config file or dict (see :mod:`octanedb.config`)."""
        from .config import open_from_config

        return open_from_config(config, **overrides)

    @staticmethod
    def verify(path: Union[str, Path]) -> Dict[str, Any]:
        """Check a database on disk; returns a report (see :func:`octanedb.storage.verify_database`)."""
        return verify_database(path)

    # ------------------------------------------------------------------ #
    # Collections
    # ------------------------------------------------------------------ #

    def _collection_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        unknown = set(kwargs) - set(_COLLECTION_OPTIONS)
        if unknown:
            raise TypeError(f"Unknown collection option(s): {', '.join(sorted(unknown))}")
        options = {
            "dimension": self.dimension,
            "index_type": self.index_type,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "max_elements": self.max_elements,
            "distance_metric": self.distance_metric,
            "embedding_model": self.embedding_model,
            "enable_text_embeddings": self.enable_text_embeddings,
            "embedding_function": self._embedding_function,
            "embedding_options": dict(self.embedding_options),
            "quantization": self.quantization,
            "backend": self.backend,
            "brute_force_threshold": self.brute_force_threshold,
            "auto_compact_ratio": self.auto_compact_ratio,
            "seed": self.seed,
        }
        if kwargs.get("embedding_function") is not None and "embedding_model" not in kwargs:
            options["embedding_model"] = None
        if kwargs.get("embedding_model") and "dimension" not in kwargs:
            options["dimension"] = None
        if kwargs.get("embedding_options"):
            options["embedding_options"].update(kwargs.pop("embedding_options"))
        options.update(kwargs)
        return options

    def create_collection(self, name: str, **kwargs: Any) -> Collection:
        """
        Create a collection. Options default to the database settings; any of
        ``dimension``, ``distance_metric``, ``embedding_model``,
        ``embedding_function``, ``quantization``, ``index_type``, ``metadata``
        (ChromaDB-style, e.g. ``{"hnsw:space": "cosine"}``) can be overridden.
        """
        with self._lock:
            self._check_writable()
            validate_collection_name(name)
            if name in self._collections:
                raise ValueError(f"Collection '{name}' already exists")
            collection = Collection(name=name, **self._collection_kwargs(kwargs))
            self._register(collection)
            self._log_op({"op": "create_collection", "c": name, "config": collection.config()})
            self._stats["collections_created"] += 1
            if self.dimension is None and collection.dimension:
                self.dimension = collection.dimension
            logger.info("Collection '%s' created", name)
            return collection

    def get_collection(self, name: str, embedding_function: Any = None) -> Collection:
        """Return an existing collection (optionally attaching an embedding function)."""
        with self._lock:
            self._check_open()
            if name not in self._collections:
                raise ValueError(f"Collection '{name}' does not exist")
            collection = self._collections[name]
            if embedding_function is not None:
                collection.set_embedding_function(embedding_function)
            return collection

    def get_or_create_collection(self, name: str, **kwargs: Any) -> Collection:
        """Return the collection, creating it with ``kwargs`` if it does not exist."""
        with self._lock:
            if name in self._collections:
                return self.get_collection(name, kwargs.get("embedding_function"))
            return self.create_collection(name, **kwargs)

    def use_collection(self, name: str) -> Collection:
        """Make ``name`` the current collection for the shortcut methods."""
        with self._lock:
            self._current_collection = self.get_collection(name)
            return self._current_collection

    def list_collections(self) -> List[str]:
        return list(self._collections)

    def delete_collection(self, name: str) -> bool:
        """Delete a collection and free its memory. Returns False if it did not exist."""
        with self._lock:
            self._check_writable()
            collection = self._collections.get(name)
            if collection is None:
                return False

            def publish() -> None:
                del self._collections[name]
                collection._release()
                if self._current_collection is collection:
                    self._current_collection = next(iter(self._collections.values()), None)

            self._log_op({"op": "drop_collection", "c": name}, publish)
            return True

    def reset(self) -> None:
        """Delete every collection."""
        with self._lock:
            for name in list(self._collections):
                self.delete_collection(name)

    def compact(self) -> Dict[str, int]:
        """Compact every collection and checkpoint persistent databases."""
        with self._lock:
            reclaimed = {name: c.compact() for name, c in self._collections.items()}
            if self._paths is not None and not self.read_only:
                self.save()
            return reclaimed

    def __contains__(self, name: str) -> bool:
        return name in self._collections

    def __len__(self) -> int:
        return sum(c.count() for c in self._collections.values())

    def __repr__(self) -> str:
        where = str(self._paths.root) if self._paths else "in-memory"
        return f"OctaneDB({where!r}, collections={self.list_collections()})"

    # ------------------------------------------------------------------ #
    # Shortcuts on the current collection (original API)
    # ------------------------------------------------------------------ #

    def _current(self) -> Collection:
        self._check_open()
        if self._current_collection is None:
            raise RuntimeError("No current collection. Use create_collection() or use_collection() first.")
        return self._current_collection

    def insert(self, vectors: Any, metadata: Any = None, ids: Any = None) -> Any:
        result = self._current().insert(vectors, metadata, ids)
        return result

    def add(self, ids: Any = None, documents: Any = None, metadatas: Any = None,
            embeddings: Any = None, **kwargs: Any) -> Dict[str, Any]:
        result = self._current().add(ids, documents, metadatas, embeddings, **kwargs)
        return result

    def add_text_documents(self, documents: Any, ids: Any = None, metadatas: Any = None,
                           batch_size: int = 32, show_progress_bar: bool = False) -> Dict[str, Any]:
        result = self._current().add_text_documents(documents, ids, metadatas, batch_size,
                                                    show_progress_bar)
        return result

    def upsert(self, ids: Any, embeddings: Any = None, metadatas: Any = None,
               documents: Any = None) -> List[Any]:
        return self._current().upsert(ids, embeddings, metadatas, documents)

    def search(self, query_vector: Any, k: int = 10, filter: Any = None,
               include_metadata: bool = False, **kwargs: Any) -> List[Tuple[Any, float, Any]]:
        return self._current().search(query_vector, k, filter, include_metadata, **kwargs)

    def search_text(self, query_text: str, k: int = 10, filter: Any = None,
                    include_metadata: bool = False, **kwargs: Any) -> List[Tuple[Any, float, Any]]:
        return self._current().search_text(query_text, k, filter, include_metadata, **kwargs)

    def search_batch(self, query_vectors: Any, k: int = 10, filter: Any = None,
                     include_metadata: bool = False, **kwargs: Any) -> List[List[Tuple[Any, float, Any]]]:
        return self._current().search_batch(query_vectors, k, filter, include_metadata, **kwargs)

    def search_text_batch(self, query_texts: List[str], k: int = 10, filter: Any = None,
                          include_metadata: bool = False, batch_size: int = 32,
                          **kwargs: Any) -> List[List[Tuple[Any, float, Any]]]:
        return self._current().search_text_batch(query_texts, k, filter, include_metadata,
                                                 batch_size, **kwargs)

    def query(self, **kwargs: Any) -> Dict[str, Any]:
        return self._current().query(**kwargs)

    def get(self, **kwargs: Any) -> Dict[str, Any]:
        return self._current().get(**kwargs)

    def update(self, id: Any = None, vector: Any = None, metadata: Any = None, **kwargs: Any) -> None:
        self._current().update(id, vector, metadata, **kwargs)

    def delete(self, id: Any = None, **kwargs: Any) -> int:
        result = self._current().delete(id, **kwargs)
        return result

    def delete_batch(self, ids: List[Any]) -> int:
        result = self._current().delete_batch(ids)
        return result

    def get_vector(self, id: Any, include_metadata: bool = False) -> Any:
        return self._current().get_vector(id, include_metadata)

    def get_document(self, doc_id: Any) -> Optional[str]:
        return self._current().get_document(doc_id)

    def list_documents(self) -> List[Any]:
        return self._current().list_documents()

    def delete_document(self, doc_id: Any) -> bool:
        result = self._current().delete_document(doc_id)
        return result

    def clear_documents(self) -> None:
        self._current().clear()

    def change_embedding_model(self, model_name: str, **kwargs: Any) -> None:
        """Switch the current collection's model and re-embed its documents."""
        collection = self._current()
        collection.change_embedding_model(model_name, **kwargs)
        self.dimension = collection.dimension

    def get_available_models(self) -> List[str]:
        return TextEmbedder.get_available_models()

    # ------------------------------------------------------------------ #
    # Info
    # ------------------------------------------------------------------ #

    def get_stats(self) -> Dict[str, Any]:
        self._update_total_stats()
        stats = dict(self._stats)
        stats["collection_count"] = len(self._collections)
        stats["current_collection"] = self._current_collection.name if self._current_collection else None
        stats["text_embeddings_enabled"] = self.enable_text_embeddings and bool(
            self.embedding_model or self._embedding_function)
        stats["embedding_model"] = self.embedding_model
        stats["persistent"] = self._paths is not None
        stats["storage_path"] = str(self._paths.root) if self._paths else None
        stats["read_only"] = self.read_only
        stats["wal_bytes"] = self._wal.size if self._wal is not None else 0
        if self._current_collection is not None:
            stats.update(self._current_collection.get_stats())
        return stats

    def get_collection_info(self, name: Optional[str] = None) -> Dict[str, Any]:
        if name is None:
            return self._current().get_collection_info()
        return self.get_collection(name).get_collection_info()

    def _update_total_stats(self) -> None:
        self._stats["total_vectors"] = sum(c.count() for c in self._collections.values())
        self._stats["total_documents"] = sum(len(c.list_documents()) for c in self._collections.values())


__all__ = ["OctaneDB", "DatabaseLockedError", "CorruptDatabaseError"]
