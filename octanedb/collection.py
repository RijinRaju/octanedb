"""
Collections: vectors, metadata and documents with incremental indexing.

Each record has a user-facing ID (``str`` or ``int``) mapped to a dense
internal *label* in the collection's :class:`~octanedb.index.VectorStore`.
Inserts are appended and linked into the HNSW graph incrementally; deletes are
tombstones that are reclaimed by :meth:`Collection.compact`. Nothing is rebuilt
from scratch on a write.
"""

import copy
import functools
import logging
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .embeddings import KNOWN_MODEL_DIMENSIONS, get_reranker, resolve_embedder
from .filters import compile_document_filter, compile_filter
from .index import (
    GRAPH_BACKENDS,
    VectorStore,
    exact_knn,
    normalize_metric,
    normalize_quantization,
    resolve_backend,
)
from .text_index import BM25Index, reciprocal_rank_fusion
from .wal import pack_array

logger = logging.getLogger(__name__)

COLLECTION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")

SearchResult = Tuple[Any, float, Optional[Dict[str, Any]]]

_GET_INCLUDE = ("metadatas", "documents")
_QUERY_INCLUDE = ("metadatas", "documents", "distances")
_VALID_INCLUDE = {"metadatas", "documents", "distances", "embeddings"}


class EmbeddingMismatchError(ValueError):
    """Raised when vectors from one embedding model would be mixed with another."""


def validate_collection_name(name: str) -> str:
    if not isinstance(name, str) or not COLLECTION_NAME_RE.match(name):
        raise ValueError(
            f"Invalid collection name {name!r}: use 1-128 letters, digits, '_', '-' or '.', "
            "starting with a letter or digit"
        )
    return name


def _normalize_id(value: Any) -> Any:
    if isinstance(value, bool):
        raise TypeError("IDs must be str or int, not bool")
    if isinstance(value, (str, int)):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.str_):
        return str(value)
    raise TypeError(f"IDs must be str or int, got {type(value).__name__}")


def _clean_value(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_clean_value(v, path) for v in value.tolist()]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_clean_value(v, path) for v in value]
    if isinstance(value, dict):
        return {str(k): _clean_value(v, f"{path}.{k}") for k, v in value.items()}
    raise TypeError(
        f"Metadata value at '{path}' has unsupported type {type(value).__name__}; "
        "use str, int, float, bool, None, lists or nested dicts"
    )


def clean_metadata(metadata: Any) -> Dict[str, Any]:
    """Validate metadata and convert NumPy values to plain Python types."""
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise TypeError(f"Metadata must be a dict, got {type(metadata).__name__}")
    out = {}
    for key, value in metadata.items():
        if not isinstance(key, str):
            raise TypeError(f"Metadata keys must be strings, got {key!r}")
        out[key] = _clean_value(value, key)
    return out


def _as_list(value: Any) -> Optional[List[Any]]:
    if value is None:
        return None
    if isinstance(value, (str, int, np.integer, dict)):
        return [value]
    return list(value)


def _looks_like_vectors(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "fiu"
    if isinstance(value, (list, tuple)) and value:
        first = value[0]
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            return True
        if isinstance(first, (list, tuple, np.ndarray)) and len(first) and isinstance(
            first[0], (int, float, np.floating)
        ):
            return True
    return False


def _locked(method: Callable) -> Callable:
    @functools.wraps(method)
    def wrapper(self: "Collection", *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class Collection:
    """
    A collection of vectors with metadata, documents and an ANN index.

    Args:
        name: Collection name.
        dimension: Vector dimension. Can be omitted when an embedding model is
            configured; it is then taken from the model.
        index_type: ``"hnsw"`` (approximate, default) or ``"flat"`` (exact).
        m, ef_construction, ef_search: HNSW parameters.
        max_elements: Kept for compatibility; collections grow as needed.
        distance_metric: ``cosine``, ``euclidean``/``l2``, ``dot``/``ip``,
            ``manhattan`` or ``chebyshev``.
        embedding_model: sentence-transformers model used for documents.
        enable_text_embeddings: Allow text embedding for this collection.
        embedding_function: Any callable ``fn(texts) -> vectors`` (overrides
            ``embedding_model``).
        embedding_options: Extra options for the model (``device``, ``offline``,
            ``backend`` such as ``"onnx"``, ``cache_folder``...).
        quantization: ``None``, ``"float16"`` or ``"int8"`` vector storage.
        backend: HNSW backend - ``"auto"``, ``"python"`` or ``"hnswlib"``.
        brute_force_threshold: Collections (or filtered subsets) up to this size
            are searched exactly, which is both faster and exact for small sets.
        auto_compact_ratio: Reclaim deleted slots when they exceed this share.
        metadata: Free-form collection-level metadata. ChromaDB keys such as
            ``"hnsw:space"`` are honoured.
    """

    def __init__(
        self,
        name: str,
        dimension: Optional[int] = None,
        index_type: str = "hnsw",
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 100,
        max_elements: int = 1000000,
        distance_metric: str = "cosine",
        storage_manager: Any = None,
        query_engine: Any = None,
        vector_utils: Any = None,
        embedding_model: Optional[str] = None,
        enable_text_embeddings: bool = True,
        *,
        embedding_function: Any = None,
        embedding_options: Optional[Dict[str, Any]] = None,
        quantization: Optional[str] = None,
        backend: str = "auto",
        brute_force_threshold: int = 10000,
        auto_compact_ratio: float = 0.5,
        seed: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.name = validate_collection_name(name)
        self.metadata = clean_metadata(metadata)
        # ChromaDB-style collection metadata
        distance_metric = self.metadata.get("hnsw:space", distance_metric)
        m = int(self.metadata.get("hnsw:M", m))
        ef_construction = int(self.metadata.get("hnsw:construction_ef", ef_construction))
        ef_search = int(self.metadata.get("hnsw:search_ef", ef_search))

        index_type = (index_type or "hnsw").lower()
        if index_type not in ("hnsw", "flat"):
            raise ValueError(f"Unsupported index type: {index_type}. Use 'hnsw' or 'flat'.")
        self.index_type = index_type
        self.m = int(m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.max_elements = int(max_elements)
        self.distance_metric = normalize_metric(distance_metric)
        self.quantization = normalize_quantization(quantization)
        self.backend = (backend or "auto").lower()
        if self.index_type == "hnsw":
            resolve_backend(self.backend, self.distance_metric)  # validate early
        self.brute_force_threshold = max(0, int(brute_force_threshold))
        self.auto_compact_ratio = float(auto_compact_ratio)
        self.seed = seed

        self.enable_text_embeddings = bool(enable_text_embeddings)
        self.embedding_model = embedding_model
        self.embedding_options = dict(embedding_options or {})
        self._embedding_function = embedding_function
        self.embedding_function_name: Optional[str] = None
        if embedding_function is not None:
            self.embedding_function_name = getattr(embedding_function, "model_name", None) or \
                getattr(embedding_function, "__name__", None) or type(embedding_function).__name__
            if not isinstance(self.embedding_function_name, str):
                self.embedding_function_name = type(embedding_function).__name__
        self._embedder: Any = None

        # Legacy constructor arguments (no longer needed, accepted for compatibility)
        self._storage_manager = storage_manager
        self._query_engine = query_engine
        self._vector_utils = vector_utils

        # The dimension is fixed by the first vectors added (or given explicitly), so raw
        # embeddings of any size can be stored even when a default model is configured.
        if (dimension is not None and embedding_function is None
              and KNOWN_MODEL_DIMENSIONS.get(embedding_model or "", dimension) != dimension):
            model_dim = KNOWN_MODEL_DIMENSIONS[embedding_model]
            logger.warning("Embedding model %s produces %d-dim vectors; using that instead of %d",
                           embedding_model, model_dim, dimension)
            dimension = model_dim

        self.dimension: Optional[int] = int(dimension) if dimension else None
        self._store: Optional[VectorStore] = None
        self._graph: Any = None
        self._ids: List[Any] = []
        self._id_to_label: Dict[Any, int] = {}
        self._metadatas: List[Optional[Dict[str, Any]]] = []
        self._documents: List[Optional[str]] = []
        self._bm25: Optional[BM25Index] = None
        self._next_id = 0
        self._lock = threading.RLock()
        self._log: Optional[Callable[[Dict[str, Any], Optional[Callable[[], None]]], None]] = None
        self._closed = False
        self._read_only = False
        if self.dimension:
            self._store = VectorStore(self.dimension, self.distance_metric, self.quantization)

        self._stats = {
            "inserts": 0,
            "searches": 0,
            "updates": 0,
            "deletes": 0,
            "text_documents": 0,
            "index_builds": 0,
            "compactions": 0,
            "last_index_build": None,
        }

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"Collection '{self.name}' is closed or was deleted")

    def _check_writable(self) -> None:
        self._check_open()
        if self._read_only:
            raise PermissionError(
                f"Database is open read-only; collection '{self.name}' cannot be modified"
            )

    def _emit(self, op: Dict[str, Any], publish: Optional[Callable[[], None]] = None) -> None:
        if self._log is not None:
            op["c"] = self.name
            self._log(op, publish)
        elif publish is not None:
            publish()

    def _ensure_store(self, dimension: int) -> VectorStore:
        if self._store is None:
            self.dimension = int(dimension)
            self._store = VectorStore(self.dimension, self.distance_metric, self.quantization)
        elif int(dimension) != self.dimension:
            raise ValueError(
                f"Vector dimension {dimension} does not match collection dimension {self.dimension}"
            )
        return self._store

    def _active(self, label: int) -> bool:
        return self._store is not None and not self._store.deleted[label]

    def _label(self, doc_id: Any) -> Optional[int]:
        return self._id_to_label.get(_normalize_id(doc_id))

    def _new_auto_ids(self, n: int, prefix: Optional[str]) -> List[Any]:
        ids: List[Any] = []
        while len(ids) < n:
            candidate: Any = self._next_id if prefix is None else f"{prefix}{self._next_id}"
            self._next_id += 1
            if candidate not in self._id_to_label:
                ids.append(candidate)
        return ids

    def _bump_next_id(self, doc_id: Any) -> None:
        if isinstance(doc_id, int):
            self._next_id = max(self._next_id, doc_id + 1)

    # Embeddings ---------------------------------------------------------- #

    @property
    def embedder(self) -> Any:
        """The collection's embedder, loaded on first use."""
        if self._embedder is None:
            if not self.enable_text_embeddings:
                raise RuntimeError("Text embeddings are disabled for this collection")
            embedder = resolve_embedder(self._embedding_function, self.embedding_model,
                                        **self.embedding_options)
            if embedder is None:
                if self.embedding_function_name:
                    raise RuntimeError(
                        f"Collection '{self.name}' was created with the custom embedding function "
                        f"'{self.embedding_function_name}'. Pass embedding_function=... when "
                        f"opening it (get_collection(name, embedding_function=fn))."
                    )
                raise RuntimeError(
                    "Text embeddings not enabled: no embedding model configured. Pass "
                    "embedding_model='all-MiniLM-L6-v2' (or embedding_function=fn)."
                )
            self._embedder = embedder
        return self._embedder

    @property
    def _text_embedder(self) -> Any:  # backwards compatibility
        try:
            return self.embedder
        except Exception:
            return None

    def set_embedding_function(self, embedding_function: Any) -> None:
        """Attach a custom embedding function (e.g. after reopening a database)."""
        self._embedding_function = embedding_function
        self._embedder = None
        if embedding_function is not None and self.embedding_function_name is None:
            self.embedding_function_name = getattr(embedding_function, "__name__", None) or \
                type(embedding_function).__name__

    def _embed(self, texts: Sequence[str], batch_size: int = 32,
               show_progress_bar: bool = False) -> np.ndarray:
        for text in texts:
            if not isinstance(text, str):
                raise TypeError(f"Documents must be strings, got {type(text).__name__}")
        embedder = self.embedder
        try:
            vectors = embedder.embed_texts(list(texts), batch_size=batch_size,
                                           show_progress_bar=show_progress_bar)
        except TypeError:
            vectors = embedder.embed_texts(list(texts))
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        dim = vectors.shape[1]
        if self.dimension is not None and dim != self.dimension:
            if self._store is None or self._store.active_count == 0:
                logger.warning("Embedding model produces %d-dim vectors; collection '%s' "
                               "dimension changed from %s", dim, self.name, self.dimension)
                self.dimension = None
                self._store = None
                self._graph = None
                self._ids, self._metadatas, self._documents = [], [], []
                self._id_to_label = {}
                self._bm25 = None
            else:
                model = getattr(embedder, "model_name", "the embedding function")
                raise EmbeddingMismatchError(
                    f"{model} produces {dim}-dimensional vectors but collection '{self.name}' holds "
                    f"{self.dimension}-dimensional vectors. Mixing models gives meaningless results; "
                    f"use change_embedding_model() to re-embed the collection."
                )
        return vectors

    # Index management -------------------------------------------------- #

    def _sync_graph(self) -> None:
        """Link any not-yet-indexed vectors into the HNSW graph (incremental)."""
        store = self._store
        if self.index_type != "hnsw" or store is None:
            return
        if self._graph is None:
            backend = resolve_backend(self.backend, self.distance_metric)
            self._graph = GRAPH_BACKENDS[backend](store, self.m, self.ef_construction, self.seed)
        if self._graph.upto < store.size:
            start = time.time()
            added = self._graph.add_until(store.size)
            if added:
                self._stats["index_builds"] += 1
                self._stats["last_index_build"] = time.time()
                logger.debug("Linked %d vectors into '%s' index in %.3fs", added, self.name,
                             time.time() - start)

    def _maybe_compact(self) -> None:
        store = self._store
        if store is not None and store.size >= 1000 and \
                store.deleted_count > self.auto_compact_ratio * store.size:
            self._compact()

    def _compact(self) -> int:
        store = self._store
        if store is None or store.deleted_count == 0:
            return 0
        keep = store.active_labels()
        removed = store.deleted_count
        mapping = {int(old): new for new, old in enumerate(keep.tolist())}
        self._store = store.compacted(keep)
        self._ids = [self._ids[old] for old in keep.tolist()]
        self._metadatas = [self._metadatas[old] for old in keep.tolist()]
        self._documents = [self._documents[old] for old in keep.tolist()]
        self._id_to_label = {doc_id: label for label, doc_id in enumerate(self._ids)}
        if self._bm25 is not None:
            self._bm25.remap(mapping)
        self._graph = None
        self._stats["compactions"] += 1
        logger.info("Compacted collection '%s': reclaimed %d slots", self.name, removed)
        return removed

    def _eligible_mask(self, where: Any = None, where_document: Any = None) -> Optional[np.ndarray]:
        predicate = compile_filter(where)
        doc_predicate = compile_document_filter(where_document)
        if predicate is None and doc_predicate is None:
            return None
        store = self._store
        mask = np.zeros(store.size if store is not None else 0, dtype=bool)
        if store is None:
            return mask
        for label in store.active_labels().tolist():
            if predicate is not None and not predicate(self._metadatas[label]):
                continue
            if doc_predicate is not None and not doc_predicate(self._documents[label]):
                continue
            mask[label] = True
        return mask

    def _knn(self, query: np.ndarray, k: int, eligible: Optional[np.ndarray] = None,
             ef: Optional[int] = None) -> List[Tuple[int, float]]:
        """Top-k labels for a prepared query; filters are applied during the search."""
        store = self._store
        if store is None or store.active_count == 0 or k <= 0:
            return []
        n_eligible = store.active_count if eligible is None else int(eligible.sum())
        if n_eligible == 0:
            return []
        exact = (
            self.index_type == "flat"
            or store.active_count <= self.brute_force_threshold
            or n_eligible <= self.brute_force_threshold
        )
        if exact:
            labels = np.flatnonzero(eligible) if eligible is not None else None
            return exact_knn(store, query, k, labels)
        self._sync_graph()
        found = self._graph.knn(query, k, max(ef or self.ef_search, k), eligible)
        if len(found) < min(k, n_eligible):
            # Graph could not reach enough matches (very selective filter): be exact.
            labels = np.flatnonzero(eligible) if eligible is not None else None
            found = exact_knn(store, query, k, labels)
        return found

    def _bm25_index(self) -> BM25Index:
        if self._bm25 is None:
            index = BM25Index()
            if self._store is not None:
                for label in self._store.active_labels().tolist():
                    doc = self._documents[label]
                    if doc:
                        index.add(label, doc)
            self._bm25 = index
        return self._bm25

    # Core write path ----------------------------------------------------- #

    def _put(self, ids: List[Any], vectors: Optional[np.ndarray],
             metadatas: Optional[List[Any]], documents: Optional[List[Optional[str]]],
             mode: str, log: bool = True, strict: bool = True) -> List[Any]:
        """
        Apply a batch of writes. ``mode`` is ``add`` (IDs must be new),
        ``upsert`` or ``update`` (IDs must exist).
        """
        self._check_writable() if log else self._check_open()
        n = len(ids)
        ids = [_normalize_id(i) for i in ids]
        if len(set(ids)) != n:
            seen, dupes = set(), set()
            for i in ids:
                (dupes if i in seen else seen).add(i)
            raise ValueError(f"Duplicate IDs in the same call: {sorted(map(str, dupes))[:5]}")
        if metadatas is not None and len(metadatas) != n:
            raise ValueError("Number of metadatas must match number of IDs")
        if documents is not None and len(documents) != n:
            raise ValueError("Number of documents must match number of IDs")
        if vectors is not None:
            vectors = np.asarray(vectors, dtype=np.float32)
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            if vectors.shape[0] != n:
                raise ValueError("Vectors, metadata, and IDs must have the same length")
            store = self._ensure_store(vectors.shape[1])
            vectors = store.check_vectors(vectors)
        clean_metas = [clean_metadata(md) for md in metadatas] if metadatas is not None else None
        if documents is not None:
            for doc in documents:
                if doc is not None and not isinstance(doc, str):
                    raise TypeError(f"Documents must be strings, got {type(doc).__name__}")

        existing = [self._id_to_label.get(i) for i in ids]
        if mode == "add":
            taken = [i for i, label in zip(ids, existing) if label is not None]
            if taken:
                raise ValueError(f"Vector ID {taken[0]} already exists")
        elif mode == "update":
            missing = [i for i, label in zip(ids, existing) if label is None]
            if missing:
                if strict:
                    raise ValueError(f"Vector ID {missing[0]} does not exist")
                keep = [j for j, label in enumerate(existing) if label is not None]
                ids = [ids[j] for j in keep]
                existing = [existing[j] for j in keep]
                vectors = vectors[keep] if vectors is not None else None
                clean_metas = [clean_metas[j] for j in keep] if clean_metas is not None else None
                documents = [documents[j] for j in keep] if documents is not None else None
                n = len(ids)
        if vectors is None and any(label is None for label in existing):
            raise ValueError("New records need embeddings or documents to embed")
        if n == 0:
            return []

        new_labels: Optional[List[int]] = None
        if vectors is not None:
            new_labels = self._store.append(vectors).tolist()
            self._ids.extend([None] * n)
            self._metadatas.extend([None] * n)
            self._documents.extend([None] * n)

        inserted = updated = 0
        for j, doc_id in enumerate(ids):
            old = existing[j]
            meta = clean_metas[j] if clean_metas is not None else None
            doc = documents[j] if documents is not None else None
            if new_labels is not None:
                label = new_labels[j]
                if old is not None:
                    if meta is None:
                        meta = self._metadatas[old]
                    if documents is None:
                        doc = self._documents[old]
                    self._tombstone(old)
                    updated += 1
                else:
                    inserted += 1
                self._ids[label] = doc_id
                self._id_to_label[doc_id] = label
                self._metadatas[label] = meta if meta is not None else {}
                self._documents[label] = doc
                if self._bm25 is not None:
                    self._bm25.add(label, doc)
            else:
                label = old
                if meta is not None:
                    self._metadatas[label] = meta
                if documents is not None:
                    self._documents[label] = doc
                    if self._bm25 is not None:
                        self._bm25.add(label, doc)
                updated += 1
            self._bump_next_id(doc_id)

        self._stats["inserts"] += inserted
        self._stats["updates"] += updated
        if documents is not None:
            self._stats["text_documents"] += sum(1 for d in documents if d is not None)

        if log:
            self._emit({
                "op": "put",
                "mode": "upsert" if vectors is not None else "update",
                "ids": ids,
                "vectors": pack_array(vectors) if vectors is not None else None,
                "metadatas": clean_metas,
                "documents": documents,
            })
        self._maybe_compact()
        return ids

    def _tombstone(self, label: int) -> None:
        self._store.mark_deleted(label)
        if self._graph is not None:
            self._graph.mark_deleted(label)
        if self._bm25 is not None:
            self._bm25.remove(label)
        old_id = self._ids[label]
        if old_id is not None and self._id_to_label.get(old_id) == label:
            del self._id_to_label[old_id]
        self._ids[label] = None
        self._metadatas[label] = None
        self._documents[label] = None

    def _delete_labels(self, labels: List[int], log: bool = True) -> int:
        self._check_writable() if log else self._check_open()
        ids = [self._ids[label] for label in labels]
        for label in labels:
            self._tombstone(label)
        self._stats["deletes"] += len(labels)
        if log and labels:
            self._emit({"op": "delete", "ids": ids})
        self._maybe_compact()
        return len(labels)

    # ------------------------------------------------------------------ #
    # Write API
    # ------------------------------------------------------------------ #

    @_locked
    def insert(self, vectors: Any, metadata: Any = None, ids: Any = None) -> Union[Any, List[Any]]:
        """
        Insert raw vectors.

        Returns the new ID for a single vector or a list of IDs. Auto-generated
        IDs are integers.
        """
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n = arr.shape[0]
        if metadata is None:
            metas = None
        elif isinstance(metadata, dict):
            metas = [metadata] if n == 1 else [dict(metadata) for _ in range(n)]
        else:
            metas = list(metadata)
        if ids is None:
            id_list = self._new_auto_ids(n, None)
        else:
            id_list = _as_list(ids)
        if len(id_list) != n or (metas is not None and len(metas) != n):
            raise ValueError("Vectors, metadata, and IDs must have the same length")
        self._put(id_list, arr, metas, None, mode="add")
        return id_list[0] if n == 1 else id_list

    @_locked
    def add(self, ids: Any = None, documents: Any = None, metadatas: Any = None,
            embeddings: Any = None, batch_size: int = 32,
            show_progress_bar: bool = False) -> Dict[str, Any]:
        """
        ChromaDB-compatible add. Give ``documents`` (embedded automatically),
        ``embeddings``, or both.
        """
        if embeddings is None and documents is not None and _looks_like_vectors(documents):
            embeddings, documents = documents, None
        docs = _as_list(documents)
        if docs is not None and not docs:
            raise ValueError("No documents provided")
        vectors = None
        if embeddings is not None:
            vectors = np.asarray(embeddings, dtype=np.float32)
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
        elif docs is None:
            raise ValueError("Either 'documents' or 'embeddings' must be provided")
        n = len(docs) if docs is not None else vectors.shape[0]
        if vectors is not None and vectors.shape[0] != n:
            raise ValueError("Number of embeddings must match number of documents")
        if isinstance(metadatas, dict):
            metas = [dict(metadatas) for _ in range(n)]
        else:
            metas = _as_list(metadatas)
        if ids is None:
            id_list = self._new_auto_ids(n, "doc_" if docs is not None else "vec_")
        else:
            id_list = _as_list(ids)
            if len(id_list) != n:
                raise ValueError("Number of IDs must match number of documents")
            for doc_id in id_list:
                if _normalize_id(doc_id) in self._id_to_label:
                    raise ValueError(f"Vector ID {doc_id} already exists")
        if vectors is None:
            vectors = self._embed(docs, batch_size, show_progress_bar)
        self._put(id_list, vectors, metas, docs, mode="add")
        result = {"ids": id_list, "embeddings": vectors, "metadatas": metas, "vector_ids": id_list}
        if docs is not None:
            result["documents"] = docs
        return result

    @_locked
    def add_text_documents(self, documents: Any, ids: Any = None, metadatas: Any = None,
                           batch_size: int = 32, show_progress_bar: bool = False) -> Dict[str, Any]:
        """Add text documents, embedding them with the collection's model."""
        if not self.enable_text_embeddings:
            raise RuntimeError("Text embeddings not enabled for this collection")
        if isinstance(documents, str):
            documents = [documents]
        if not documents:
            raise ValueError("No documents provided")
        return self.add(ids=ids, documents=list(documents), metadatas=metadatas,
                        batch_size=batch_size, show_progress_bar=show_progress_bar)

    @_locked
    def upsert(self, ids: Any, embeddings: Any = None, metadatas: Any = None,
               documents: Any = None) -> List[Any]:
        """Insert new records and replace existing ones (ChromaDB-compatible)."""
        id_list = _as_list(ids)
        docs = _as_list(documents)
        vectors = None
        if embeddings is not None:
            vectors = np.asarray(embeddings, dtype=np.float32)
        elif docs is not None:
            vectors = self._embed(docs)
        metas = [dict(metadatas) for _ in id_list] if isinstance(metadatas, dict) else _as_list(metadatas)
        return self._put(id_list, vectors, metas, docs, mode="upsert")

    @_locked
    def update(self, id: Any = None, vector: Any = None, metadata: Optional[Dict[str, Any]] = None,
               *, ids: Any = None, embeddings: Any = None, metadatas: Any = None,
               documents: Any = None) -> None:
        """
        Update existing records.

        ``update(id, vector, metadata)`` updates one record (original API);
        ``update(ids=[...], embeddings=..., metadatas=..., documents=...)``
        updates many (ChromaDB API). Changing ``documents`` without
        ``embeddings`` re-embeds them.
        """
        if ids is None:
            if isinstance(id, (list, tuple)):
                ids = list(id)
                if embeddings is None and vector is not None:
                    embeddings = vector
                if metadatas is None and metadata is not None:
                    metadatas = metadata
            elif id is not None:
                ids = [id]
                if vector is not None:
                    embeddings = [np.asarray(vector, dtype=np.float32).reshape(-1)]
                if metadata is not None:
                    metadatas = [metadata]
            else:
                raise ValueError("update() needs an id or ids")
        id_list = _as_list(ids)
        docs = _as_list(documents)
        vectors = np.asarray(embeddings, dtype=np.float32) if embeddings is not None else None
        if vectors is None and docs is not None:
            vectors = self._embed(docs)
        metas = [dict(metadatas) for _ in id_list] if isinstance(metadatas, dict) else _as_list(metadatas)
        if vectors is None and metas is None and docs is None:
            raise ValueError("update() needs embeddings, metadatas or documents")
        self._put(id_list, vectors, metas, docs, mode="update")

    @_locked
    def delete(self, id: Any = None, *, ids: Any = None, where: Any = None,
               where_document: Any = None) -> int:
        """
        Delete records by ID and/or filter. Returns how many were deleted.

        ``delete(id)`` deletes one record and raises if it does not exist.
        ``delete(ids=[...], where={...})`` follows ChromaDB: unknown IDs are
        ignored and both conditions must match.
        """
        self._check_open()
        if id is not None and ids is None and where is None and where_document is None \
                and not isinstance(id, (list, tuple)):
            label = self._label(id)
            if label is None:
                raise ValueError(f"Vector ID {id} does not exist")
            return self._delete_labels([label])
        if isinstance(id, (list, tuple)) and ids is None:
            ids = id
        if ids is None and where is None and where_document is None:
            raise ValueError("delete() needs ids, where or where_document")
        if self._store is None:
            return 0
        if ids is not None:
            labels = [self._label(i) for i in _as_list(ids)]
            labels = [label for label in labels if label is not None]
        else:
            labels = self._store.active_labels().tolist()
        if where is not None or where_document is not None:
            mask = self._eligible_mask(where, where_document)
            labels = [label for label in labels if mask[label]]
        return self._delete_labels(sorted(set(labels)))

    @_locked
    def delete_batch(self, ids: Iterable[Any]) -> int:
        """Delete several IDs; raises before deleting anything if one is missing."""
        id_list = list(ids)
        labels = []
        for doc_id in id_list:
            label = self._label(doc_id)
            if label is None:
                raise ValueError(f"Vector ID {doc_id} does not exist")
            labels.append(label)
        return self._delete_labels(sorted(set(labels)))

    @_locked
    def clear(self, log: bool = True) -> None:
        """Remove every record from the collection."""
        self._check_writable() if log else self._check_open()
        dimension = self.dimension
        self._store = VectorStore(dimension, self.distance_metric, self.quantization) if dimension else None
        self._graph = None
        self._ids, self._metadatas, self._documents = [], [], []
        self._id_to_label = {}
        self._bm25 = None
        self._next_id = 0
        if log:
            self._emit({"op": "clear"})
        logger.info("Collection '%s' cleared", self.name)

    clear_documents = clear

    @_locked
    def delete_document(self, doc_id: Any) -> bool:
        """Delete one record by ID; returns False if it does not exist."""
        label = self._label(doc_id)
        if label is None:
            return False
        self._delete_labels([label])
        return True

    @_locked
    def change_embedding_model(self, model_name: Optional[str] = None, *,
                               embedding_function: Any = None, **options: Any) -> None:
        """
        Switch embedding model and re-embed every stored document so the
        collection never mixes vectors from different models.
        """
        self._check_writable()
        if model_name is None and embedding_function is None:
            raise ValueError("Give a model name or an embedding_function")
        store = self._store
        labels = store.active_labels().tolist() if store is not None else []
        missing = [self._ids[label] for label in labels if self._documents[label] is None]
        if missing:
            raise ValueError(
                f"Cannot re-embed {len(missing)} record(s) without document text "
                f"(e.g. {missing[0]!r}); delete them or keep the current model"
            )
        # Build and validate against fresh storage, keeping the live collection
        # (including its embedder and indexes) intact until the WAL append succeeds.
        staged = copy.copy(self)
        staged.embedding_model = model_name
        staged.embedding_options = {**self.embedding_options, **options}
        staged.embedding_function_name = None
        staged.set_embedding_function(embedding_function)
        staged.dimension = int(staged.embedder.dimension)
        if staged.dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        staged.clear(log=False)
        staged._stats = dict(self._stats)
        staged._next_id = self._next_id
        if labels:
            documents = [self._documents[i] for i in labels]
            vectors = staged.embedder.embed_texts(documents.copy())
            staged._put([self._ids[i] for i in labels], vectors,
                        [self._metadatas[i] for i in labels], documents, mode="add", log=False)

        def publish() -> None:
            # Preserve references held by callers and the owning database.
            self.__dict__ = staged.__dict__

        state = staged.to_state()
        state["store"] = {k: pack_array(v) for k, v in state["store"].items()}
        self._emit({"op": "reembed", "state": state}, publish)
        logger.info("Collection '%s' re-embedded with %s", self.name,
                    model_name or self.embedding_function_name)

    # ------------------------------------------------------------------ #
    # Read API
    # ------------------------------------------------------------------ #

    def _rows(self, labels: List[int], include: Sequence[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"ids": [self._ids[label] for label in labels]}
        out["metadatas"] = [dict(self._metadatas[label] or {}) for label in labels] \
            if "metadatas" in include else None
        out["documents"] = [self._documents[label] for label in labels] \
            if "documents" in include else None
        if "embeddings" in include:
            out["embeddings"] = self._store.original(labels) if labels else \
                np.zeros((0, self.dimension or 0), dtype=np.float32)
        else:
            out["embeddings"] = None
        out["included"] = list(include)
        return out

    @staticmethod
    def _check_include(include: Sequence[str]) -> List[str]:
        include = list(include)
        bad = set(include) - _VALID_INCLUDE
        if bad:
            raise ValueError(f"Unknown include value(s): {sorted(bad)}")
        return include

    @_locked
    def get(self, ids: Any = None, where: Any = None, limit: Optional[int] = None,
            offset: Optional[int] = None, where_document: Any = None,
            include: Sequence[str] = _GET_INCLUDE) -> Dict[str, Any]:
        """Fetch records by ID and/or filter (ChromaDB-compatible)."""
        self._check_open()
        include = self._check_include(include)
        if self._store is None:
            labels: List[int] = []
        elif ids is not None:
            labels = [self._label(i) for i in _as_list(ids)]
            labels = [label for label in labels if label is not None]
        else:
            labels = self._store.active_labels().tolist()
        if where is not None or where_document is not None:
            mask = self._eligible_mask(where, where_document)
            labels = [label for label in labels if mask[label]]
        start = int(offset or 0)
        labels = labels[start:start + int(limit)] if limit is not None else labels[start:]
        return self._rows(labels, include)

    @_locked
    def peek(self, limit: int = 10) -> Dict[str, Any]:
        """First ``limit`` records with their embeddings."""
        return self.get(limit=limit, include=["embeddings", "metadatas", "documents"])

    @_locked
    def get_document(self, doc_id: Any) -> Optional[str]:
        self._check_open()
        label = self._label(doc_id)
        return None if label is None else self._documents[label]

    @_locked
    def list_documents(self) -> List[Any]:
        self._check_open()
        if self._store is None:
            return []
        return [self._ids[label] for label in self._store.active_labels().tolist()
                if self._documents[label] is not None]

    @_locked
    def get_vector(self, id: Any, include_metadata: bool = False) -> Any:
        self._check_open()
        label = self._label(id)
        if label is None:
            raise ValueError(f"Vector ID {id} does not exist")
        vector = self._store.original([label])[0]
        if include_metadata:
            return vector, dict(self._metadatas[label] or {})
        return vector

    def count(self) -> int:
        self._check_open()
        return self._store.active_count if self._store is not None else 0

    def __len__(self) -> int:
        return self.count()

    def __contains__(self, id: Any) -> bool:
        try:
            return self._label(id) is not None
        except TypeError:
            return False

    # ------------------------------------------------------------------ #
    # Search API
    # ------------------------------------------------------------------ #

    def _format(self, found: List[Tuple[int, float]], include_metadata: bool) -> List[SearchResult]:
        return [
            (self._ids[label], float(score),
             dict(self._metadatas[label] or {}) if include_metadata else None)
            for label, score in found
        ]

    @_locked
    def search(self, query_vector: Any, k: int = 10, filter: Any = None,
               include_metadata: bool = False, *, where_document: Any = None,
               ef: Optional[int] = None) -> List[SearchResult]:
        """
        Nearest neighbours of ``query_vector``.

        Returns ``(id, distance, metadata)`` tuples, closest first. Filters are
        applied during the search, so up to ``k`` matching results are always
        returned when that many exist.
        """
        self._check_open()
        if self._store is None:
            return []
        query = self._store.prepare_query(query_vector)
        eligible = self._eligible_mask(filter, where_document)
        found = self._knn(query, int(k), eligible, ef)
        self._stats["searches"] += 1
        return self._format(found, include_metadata)

    @_locked
    def search_batch(self, query_vectors: Any, k: int = 10, filter: Any = None,
                     include_metadata: bool = False, *, where_document: Any = None,
                     ef: Optional[int] = None) -> List[List[SearchResult]]:
        """Search several query vectors at once."""
        self._check_open()
        queries = np.asarray(query_vectors, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        if self._store is None:
            return [[] for _ in range(len(queries))]
        eligible = self._eligible_mask(filter, where_document)
        results = []
        for q in queries:
            found = self._knn(self._store.prepare_query(q), int(k), eligible, ef)
            results.append(self._format(found, include_metadata))
        self._stats["searches"] += len(queries)
        return results

    def _text_candidates(self, query_text: str, n: int, mode: str,
                         eligible: Optional[np.ndarray], hybrid_alpha: float,
                         ef: Optional[int]) -> List[Tuple[int, float]]:
        if mode in ("vector", "semantic", "dense"):
            if self._store is None:
                return []
            vector = self._embed([query_text])[0]
            return self._knn(self._store.prepare_query(vector), n, eligible, ef)
        if mode in ("keyword", "bm25", "text", "sparse"):
            return self._bm25_index().search(query_text, n, eligible)
        if mode == "hybrid":
            fetch = max(2 * n, 20)
            dense: List[Tuple[int, float]] = []
            if self._store is not None and self._store.active_count:
                vector = self._embed([query_text])[0]
                dense = self._knn(self._store.prepare_query(vector), fetch, eligible, ef)
            sparse = self._bm25_index().search(query_text, fetch, eligible)
            alpha = min(max(float(hybrid_alpha), 0.0), 1.0)
            fused = reciprocal_rank_fusion([[l for l, _ in dense], [l for l, _ in sparse]],
                                           weights=[alpha, 1.0 - alpha])
            return fused[:n]
        raise ValueError(f"Unknown search mode '{mode}'. Use 'vector', 'keyword' or 'hybrid'.")

    @_locked
    def search_text(self, query_text: str, k: int = 10, filter: Any = None,
                    include_metadata: bool = False, *, mode: str = "vector",
                    where_document: Any = None, rerank: Any = None,
                    rerank_candidates: int = 50, hybrid_alpha: float = 0.5,
                    ef: Optional[int] = None) -> List[SearchResult]:
        """
        Search with a text query.

        Args:
            mode: ``"vector"`` (semantic, default), ``"keyword"`` (BM25) or
                ``"hybrid"`` (both, fused with Reciprocal Rank Fusion).
            rerank: ``True`` for the default local cross-encoder, a model name,
                or a callable ``fn(query, documents) -> scores``.
            rerank_candidates: How many candidates the reranker re-scores.
            hybrid_alpha: Weight of the vector ranking in hybrid mode (0-1).

        Returns ``(id, value, metadata)`` tuples. ``value`` is a distance
        (lower is better) in vector mode and a relevance score (higher is
        better) in keyword, hybrid or reranked searches.
        """
        self._check_open()
        if not isinstance(query_text, str):
            raise TypeError("query_text must be a string")
        mode = (mode or "vector").lower()
        eligible = self._eligible_mask(filter, where_document)
        n = max(int(k), int(rerank_candidates)) if rerank else int(k)
        found = self._text_candidates(query_text, n, mode, eligible, hybrid_alpha, ef)
        if rerank and found:
            reranker = get_reranker(rerank, **({} if callable(rerank) else
                                               {k_: v for k_, v in self.embedding_options.items()
                                                if k_ in ("device", "offline")}))
            docs = [self._documents[label] or "" for label, _ in found]
            scores = np.asarray(reranker(query_text, docs), dtype=np.float32).reshape(-1)
            order = np.argsort(-scores, kind="stable")[: int(k)]
            found = [(found[i][0], float(scores[i])) for i in order]
        else:
            found = found[: int(k)]
        self._stats["searches"] += 1
        return self._format(found, include_metadata)

    @_locked
    def search_text_batch(self, query_texts: Sequence[str], k: int = 10, filter: Any = None,
                          include_metadata: bool = False, batch_size: int = 32,
                          **kwargs: Any) -> List[List[SearchResult]]:
        """Search several text queries."""
        mode = kwargs.get("mode", "vector")
        if mode == "vector" and not kwargs.get("rerank"):
            vectors = self._embed(list(query_texts), batch_size)
            return self.search_batch(vectors, k, filter, include_metadata,
                                     where_document=kwargs.get("where_document"),
                                     ef=kwargs.get("ef"))
        return [self.search_text(q, k, filter, include_metadata, **kwargs) for q in query_texts]

    @_locked
    def query(self, query_embeddings: Any = None, query_texts: Any = None, n_results: int = 10,
              where: Any = None, where_document: Any = None,
              include: Sequence[str] = _QUERY_INCLUDE) -> Dict[str, Any]:
        """ChromaDB-compatible query returning lists of results per query."""
        self._check_open()
        include = self._check_include(include)
        if query_embeddings is None:
            if query_texts is None:
                raise ValueError("query() needs query_embeddings or query_texts")
            texts = [query_texts] if isinstance(query_texts, str) else list(query_texts)
            queries = self._embed(texts)
        else:
            queries = np.asarray(query_embeddings, dtype=np.float32)
            if queries.ndim == 1:
                queries = queries.reshape(1, -1)
        eligible = self._eligible_mask(where, where_document)
        out: Dict[str, Any] = {"ids": [], "distances": [] if "distances" in include else None,
                               "metadatas": [] if "metadatas" in include else None,
                               "documents": [] if "documents" in include else None,
                               "embeddings": [] if "embeddings" in include else None,
                               "included": include}
        for q in queries:
            found = [] if self._store is None else \
                self._knn(self._store.prepare_query(q), int(n_results), eligible)
            labels = [label for label, _ in found]
            rows = self._rows(labels, include)
            out["ids"].append(rows["ids"])
            if out["distances"] is not None:
                out["distances"].append([float(d) for _, d in found])
            for key in ("metadatas", "documents", "embeddings"):
                if out[key] is not None:
                    out[key].append(rows[key])
        self._stats["searches"] += len(queries)
        return out

    # ------------------------------------------------------------------ #
    # Maintenance and info
    # ------------------------------------------------------------------ #

    @_locked
    def compact(self) -> int:
        """Reclaim space used by deleted records. Returns slots reclaimed."""
        removed = self._compact()
        self._sync_graph()
        return removed

    def optimize_index(self) -> None:
        """Compact and make sure every vector is linked into the index."""
        self.compact()

    @_locked
    def _build_index(self) -> None:
        """Index any pending vectors now (otherwise done lazily on first search)."""
        self._sync_graph()

    def config(self) -> Dict[str, Any]:
        """Serializable collection configuration."""
        safe_options = {k: v for k, v in self.embedding_options.items()
                        if isinstance(v, (str, int, float, bool)) or v is None}
        return {
            "name": self.name,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "max_elements": self.max_elements,
            "distance_metric": self.distance_metric,
            "quantization": self.quantization,
            "backend": self.backend,
            "brute_force_threshold": self.brute_force_threshold,
            "auto_compact_ratio": self.auto_compact_ratio,
            "enable_text_embeddings": self.enable_text_embeddings,
            "embedding_model": self.embedding_model,
            "embedding_function_name": self.embedding_function_name,
            "embedding_options": safe_options,
            "metadata": self.metadata,
            "next_id": self._next_id,
        }

    @_locked
    def get_stats(self) -> Dict[str, Any]:
        stats = dict(self._stats)
        store = self._store
        stats["vector_count"] = self.count()
        stats["metadata_count"] = self.count()
        stats["document_count"] = len(self.list_documents())
        stats["deleted_slots"] = store.deleted_count if store is not None else 0
        stats["index_built"] = self._graph is not None
        stats["index_needs_rebuild"] = False
        stats["pending_index"] = (store.size - self._graph.upto) if (store is not None and self._graph is not None) else (store.size if store is not None else 0)
        stats["memory_bytes"] = store.nbytes if store is not None else 0
        stats["index_stats"] = {
            "index_type": self.index_type,
            "backend": getattr(self._graph, "name", None),
            "indexed": getattr(self._graph, "count", 0),
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
        }
        return stats

    @_locked
    def get_collection_info(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dimension": self.dimension,
            "num_vectors": self.count(),
            "num_documents": len(self.list_documents()),
            "index_type": self.index_type,
            "distance_metric": self.distance_metric,
            "quantization": self.quantization,
            "index_built": self._graph is not None,
            "text_embeddings_enabled": self.enable_text_embeddings and bool(
                self.embedding_model or self._embedding_function),
            "embedding_model": self.embedding_model or self.embedding_function_name,
            "metadata": dict(self.metadata),
            "stats": dict(self._stats),
        }

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    @_locked
    def to_state(self) -> Dict[str, Any]:
        """Everything needed to restore the collection (used by storage)."""
        graph_state = None
        if self._graph is not None and self._graph.upto > 0:
            graph_state = self._graph.state()
        return {
            "config": self.config(),
            "store": self._store.state() if self._store is not None else None,
            "ids": list(self._ids),
            "metadatas": list(self._metadatas),
            "documents": list(self._documents),
            "graph": graph_state,
            "stats": dict(self._stats),
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any], embedding_function: Any = None,
                   **overrides: Any) -> "Collection":
        config = dict(state["config"])
        name = config.pop("name")
        next_id = config.pop("next_id", 0)
        function_name = config.pop("embedding_function_name", None)
        config.update({k: v for k, v in overrides.items() if v is not None})
        if config.get("index_type", "hnsw") == "hnsw":
            try:
                resolve_backend(config.get("backend", "auto"), config.get("distance_metric", "cosine"))
            except (ImportError, ValueError) as exc:
                logger.warning("Collection '%s': %s; using the default index backend", name, exc)
                config["backend"] = "auto"
        collection = cls(name=name, embedding_function=embedding_function, **config)
        if collection.embedding_function_name is None:
            collection.embedding_function_name = function_name
        collection._next_id = int(next_id)
        store_state = state.get("store")
        if store_state is not None and collection.dimension:
            collection._store = VectorStore.from_state(collection.dimension, collection.distance_metric,
                                                       collection.quantization, store_state)
            n = collection._store.size
            ids = list(state["ids"])
            metas = list(state["metadatas"])
            docs = list(state["documents"])
            if not (len(ids) == len(metas) == len(docs) == n):
                raise ValueError(f"Collection '{name}' is inconsistent: {n} vectors, {len(ids)} ids")
            deleted = collection._store.deleted
            collection._ids = ids
            collection._metadatas = metas
            collection._documents = docs
            collection._id_to_label = {}
            for label, doc_id in enumerate(ids):
                if not deleted[label]:
                    if doc_id is None:
                        raise ValueError(f"Collection '{name}' has a record without an ID")
                    collection._id_to_label[doc_id] = label
            graph_state = state.get("graph")
            if graph_state is not None and collection.index_type == "hnsw":
                collection._graph = cls._restore_graph(collection, graph_state)
        collection._stats.update({k: v for k, v in (state.get("stats") or {}).items()
                                  if k in collection._stats})
        return collection

    @staticmethod
    def _restore_graph(collection: "Collection", graph_state: Dict[str, Any]) -> Any:
        saved_backend = graph_state.get("backend", "python")
        try:
            wanted = resolve_backend(collection.backend, collection.distance_metric)
        except Exception:
            wanted = "python"
        if wanted != saved_backend:
            logger.info("Index of '%s' was built with %s; it will be rebuilt with %s",
                        collection.name, saved_backend, wanted)
            return None
        try:
            graph = GRAPH_BACKENDS[saved_backend].from_state(
                collection._store, graph_state, collection.m, collection.ef_construction,
                collection.seed)
        except Exception as exc:  # corrupted or incompatible graph: rebuild lazily
            logger.warning("Index of '%s' could not be restored (%s); it will be rebuilt",
                           collection.name, exc)
            return None
        if graph.upto > collection._store.size:
            logger.warning("Index of '%s' is ahead of its data; it will be rebuilt", collection.name)
            return None
        return graph

    def _release(self) -> None:
        """Free memory held by the collection (after close or delete)."""
        with self._lock:
            self._store = None
            self._graph = None
            self._ids, self._metadatas, self._documents = [], [], []
            self._id_to_label = {}
            self._bm25 = None
            self._embedder = None
            self._log = None
            self._closed = True

    def __repr__(self) -> str:
        return (f"Collection(name={self.name!r}, count={self.count()}, dimension={self.dimension}, "
                f"metric={self.distance_metric!r})")
