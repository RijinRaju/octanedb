"""
Vector storage and approximate nearest-neighbour indexes for OctaneDB.

The building blocks are:

* :class:`VectorStore` - a growable, optionally quantized array of vectors
  addressed by dense integer *labels*, with vectorised distance computation
  and tombstones for deletes.
* :class:`PythonHNSWGraph` - an incremental HNSW graph (Malkov & Yashunin)
  written in pure Python/NumPy. New vectors are linked into the existing graph;
  nothing is ever rebuilt from scratch on insert.
* :class:`HnswlibGraph` - the same interface backed by the optional ``hnswlib``
  C++ library (``pip install octanedb[fast]``), used automatically when
  installed.
* :class:`HNSWIndex` and :class:`FlatIndex` - standalone index classes with the
  original ``build`` / ``search`` API.
"""

import heapq
import logging
import math
import os
import random
import tempfile
import time
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:  # Optional fast backend
    import hnswlib  # type: ignore

    HNSWLIB_AVAILABLE = True
except Exception:  # pragma: no cover - depends on environment
    hnswlib = None
    HNSWLIB_AVAILABLE = False


class IndexType(Enum):
    """Supported index types."""

    HNSW = "hnsw"
    FLAT = "flat"


_METRIC_ALIASES = {
    "cosine": "cosine",
    "euclidean": "euclidean",
    "l2": "euclidean",
    "dot": "dot",
    "ip": "dot",
    "inner_product": "dot",
    "dot_product": "dot",
    "manhattan": "manhattan",
    "l1": "manhattan",
    "chebyshev": "chebyshev",
    "linf": "chebyshev",
}

SUPPORTED_METRICS = ("cosine", "euclidean", "dot", "manhattan", "chebyshev")
SUPPORTED_QUANTIZATION = (None, "float16", "int8")


def normalize_metric(metric: str) -> str:
    """Map a metric name or alias (``l2``, ``ip``...) to its canonical name."""
    key = str(metric).lower().strip()
    if key not in _METRIC_ALIASES:
        raise ValueError(
            f"Unsupported distance metric '{metric}'. Use one of: {', '.join(SUPPORTED_METRICS)}"
        )
    return _METRIC_ALIASES[key]


def normalize_quantization(quantization: Optional[str]) -> Optional[str]:
    """Validate a quantization setting (``None``, ``"float16"`` or ``"int8"``)."""
    if quantization in (None, "", "none", "float32", False):
        return None
    key = str(quantization).lower()
    if key in ("fp16", "half"):
        key = "float16"
    if key not in ("float16", "int8"):
        raise ValueError(f"Unsupported quantization '{quantization}'. Use None, 'float16' or 'int8'.")
    return key


def raw_distances(metric: str, query: np.ndarray, matrix: np.ndarray,
                  sqnorms: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Distances between one query and the rows of ``matrix`` (both already in
    search space, i.e. unit-normalised for cosine). Smaller is closer.
    """
    if matrix.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    if metric == "cosine":
        return (1.0 - matrix @ query).astype(np.float32, copy=False)
    if metric == "dot":
        return (-(matrix @ query)).astype(np.float32, copy=False)
    if metric == "euclidean":
        if sqnorms is None:
            sqnorms = np.einsum("ij,ij->i", matrix, matrix)
        sq = sqnorms - 2.0 * (matrix @ query) + float(query @ query)
        return np.sqrt(np.maximum(sq, 0.0)).astype(np.float32, copy=False)
    if metric == "manhattan":
        return np.abs(matrix - query).sum(axis=1).astype(np.float32, copy=False)
    if metric == "chebyshev":
        return np.abs(matrix - query).max(axis=1).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported metric {metric}")


def pairwise_distances(metric: str, matrix: np.ndarray) -> np.ndarray:
    """All-pairs distances between the rows of ``matrix`` (search space)."""
    if metric == "cosine":
        return 1.0 - matrix @ matrix.T
    if metric == "dot":
        return -(matrix @ matrix.T)
    if metric == "euclidean":
        sq = np.einsum("ij,ij->i", matrix, matrix)
        return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (matrix @ matrix.T), 0.0))
    return np.stack([raw_distances(metric, row, matrix) for row in matrix])


class VectorStore:
    """
    Growable vector array with optional quantization and tombstones.

    Vectors are kept in *search space*: unit-normalised for the cosine metric
    (the original norm is kept so the original vector can be returned).
    ``float16`` halves memory with negligible accuracy loss; ``int8`` uses a
    per-vector scale and cuts memory by 4x.
    """

    _CHUNK = 65536

    def __init__(self, dimension: int, metric: str = "cosine",
                 quantization: Optional[str] = None, capacity: int = 0):
        if dimension is None or int(dimension) <= 0:
            raise ValueError("dimension must be a positive integer")
        self.dimension = int(dimension)
        self.metric = normalize_metric(metric)
        self.quantization = normalize_quantization(quantization)
        self._dtype = {None: np.float32, "float16": np.float16, "int8": np.int8}[self.quantization]
        capacity = max(0, int(capacity))
        self._data = np.zeros((capacity, self.dimension), dtype=self._dtype)
        self._scales = np.ones(capacity, dtype=np.float32)
        self._norms = np.zeros(capacity, dtype=np.float32)
        self._sqnorms = np.zeros(capacity, dtype=np.float32)
        self._deleted = np.zeros(capacity, dtype=bool)
        self.size = 0
        self.deleted_count = 0

    # ------------------------------------------------------------------ #
    # Capacity and encoding
    # ------------------------------------------------------------------ #

    def _ensure_capacity(self, needed: int) -> None:
        capacity = self._data.shape[0]
        if needed <= capacity:
            return
        new_capacity = max(needed, int(capacity * 1.5) + 64)

        def grow(arr: np.ndarray, fill: Any = 0) -> np.ndarray:
            shape = (new_capacity,) + arr.shape[1:]
            out = np.full(shape, fill, dtype=arr.dtype)
            out[: self.size] = arr[: self.size]
            return out

        self._data = grow(self._data)
        self._scales = grow(self._scales, 1.0)
        self._norms = grow(self._norms)
        self._sqnorms = grow(self._sqnorms)
        self._deleted = grow(self._deleted, False)

    def check_vectors(self, vectors: Any) -> np.ndarray:
        """Convert input to a validated float32 2-D array."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"Vectors must be 1-D or 2-D, got shape {arr.shape}")
        if arr.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension {arr.shape[1]} does not match collection dimension {self.dimension}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Vectors contain NaN or infinite values")
        return arr

    def _to_search_space(self, arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        norms = np.linalg.norm(arr, axis=1).astype(np.float32)
        if self.metric == "cosine":
            safe = np.where(norms > 0, norms, 1.0)
            arr = arr / safe[:, None]
        return arr.astype(np.float32, copy=False), norms

    def _encode(self, arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.quantization is None:
            return arr, np.ones(len(arr), dtype=np.float32)
        if self.quantization == "float16":
            return arr.astype(np.float16), np.ones(len(arr), dtype=np.float32)
        max_abs = np.abs(arr).max(axis=1)
        scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
        codes = np.clip(np.rint(arr / scales[:, None]), -127, 127).astype(np.int8)
        return codes, scales

    def prepare_query(self, query: Any) -> np.ndarray:
        """Validate a query vector and move it into search space."""
        arr = np.asarray(query, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.dimension:
            raise ValueError(
                f"Query vector dimension {arr.shape[0]} does not match collection dimension {self.dimension}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Query vector contains NaN or infinite values")
        if self.metric == "cosine":
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr = arr / norm
        return arr.astype(np.float32, copy=False)

    def append(self, vectors: Any) -> np.ndarray:
        """Append vectors and return their labels."""
        arr = self.check_vectors(vectors)
        n = arr.shape[0]
        search, norms = self._to_search_space(arr)
        codes, scales = self._encode(search)
        start = self.size
        self._ensure_capacity(start + n)
        self._data[start:start + n] = codes
        self._scales[start:start + n] = scales
        self._norms[start:start + n] = norms
        self.size = start + n
        decoded = self.decode(np.arange(start, start + n))
        self._sqnorms[start:start + n] = np.einsum("ij,ij->i", decoded, decoded)
        self._deleted[start:start + n] = False
        return np.arange(start, start + n, dtype=np.int64)

    # ------------------------------------------------------------------ #
    # Access
    # ------------------------------------------------------------------ #

    def decode(self, labels: Any = None) -> np.ndarray:
        """Return float32 search-space vectors for ``labels`` (all if None)."""
        if labels is None:
            codes = self._data[: self.size]
            scales = self._scales[: self.size]
        elif isinstance(labels, slice):
            codes = self._data[labels]
            scales = self._scales[labels]
        else:
            idx = np.asarray(labels, dtype=np.int64)
            codes = self._data[idx]
            scales = self._scales[idx]
        if self.quantization is None:
            return codes
        out = codes.astype(np.float32)
        if self.quantization == "int8":
            out *= scales[:, None]
        return out

    def decode_one(self, label: int) -> np.ndarray:
        return self.decode(np.array([label]))[0]

    def original(self, labels: Any) -> np.ndarray:
        """Return vectors in their original (un-normalised) space."""
        idx = np.asarray(labels, dtype=np.int64)
        out = np.array(self.decode(idx), dtype=np.float32, copy=True)
        if self.metric == "cosine":
            out *= self._norms[idx][:, None]
        return out

    def distances(self, query: np.ndarray, labels: Optional[np.ndarray] = None) -> np.ndarray:
        """Distances from a prepared query to ``labels`` (or every stored vector)."""
        if labels is None:
            total = self.size
            out = np.empty(total, dtype=np.float32)
            for start in range(0, total, self._CHUNK):
                stop = min(total, start + self._CHUNK)
                block = self.decode(slice(start, stop))
                out[start:stop] = raw_distances(self.metric, query, block, self._sqnorms[start:stop])
            return out
        labels = np.asarray(labels, dtype=np.int64)
        if len(labels) <= self._CHUNK:
            return raw_distances(self.metric, query, self.decode(labels), self._sqnorms[labels])
        out = np.empty(len(labels), dtype=np.float32)
        for start in range(0, len(labels), self._CHUNK):
            part = labels[start:start + self._CHUNK]
            out[start:start + len(part)] = raw_distances(
                self.metric, query, self.decode(part), self._sqnorms[part]
            )
        return out

    # ------------------------------------------------------------------ #
    # Deletes
    # ------------------------------------------------------------------ #

    @property
    def deleted(self) -> np.ndarray:
        return self._deleted[: self.size]

    def mark_deleted(self, label: int) -> None:
        if not self._deleted[label]:
            self._deleted[label] = True
            self.deleted_count += 1

    @property
    def active_count(self) -> int:
        return self.size - self.deleted_count

    def active_labels(self) -> np.ndarray:
        return np.flatnonzero(~self._deleted[: self.size])

    def compacted(self, keep: np.ndarray) -> "VectorStore":
        """Return a new store holding only ``keep`` labels, renumbered 0..n-1."""
        keep = np.asarray(keep, dtype=np.int64)
        new = VectorStore(self.dimension, self.metric, self.quantization, capacity=len(keep))
        n = len(keep)
        new._data[:n] = self._data[keep]
        new._scales[:n] = self._scales[keep]
        new._norms[:n] = self._norms[keep]
        new._sqnorms[:n] = self._sqnorms[keep]
        new.size = n
        return new

    @property
    def nbytes(self) -> int:
        return int(self._data[: self.size].nbytes + self.size * 13)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def state(self) -> Dict[str, np.ndarray]:
        n = self.size
        state = {
            "codes": self._data[:n],
            "norms": self._norms[:n],
            "deleted": self._deleted[:n],
        }
        if self.quantization == "int8":
            state["scales"] = self._scales[:n]
        return state

    @classmethod
    def from_state(cls, dimension: int, metric: str, quantization: Optional[str],
                   state: Dict[str, np.ndarray]) -> "VectorStore":
        codes = np.asarray(state["codes"])
        n = codes.shape[0]
        store = cls(dimension, metric, quantization, capacity=n)
        if n:
            store._data[:n] = codes.astype(store._dtype, copy=False)
            if "scales" in state and state["scales"] is not None:
                store._scales[:n] = state["scales"]
            store._norms[:n] = state["norms"]
            store._deleted[:n] = state["deleted"]
            store.size = n
            decoded = store.decode(slice(0, n))
            store._sqnorms[:n] = np.einsum("ij,ij->i", decoded, decoded)
            store.deleted_count = int(store._deleted[:n].sum())
        return store


# ---------------------------------------------------------------------- #
# Graph backends
# ---------------------------------------------------------------------- #


class PythonHNSWGraph:
    """
    Incremental HNSW graph in pure Python/NumPy.

    Implements the algorithm from Malkov & Yashunin (2018): exponentially
    distributed levels, greedy descent through the upper layers, beam search
    (``ef``) in each layer, and the neighbour-selection heuristic that keeps
    the graph navigable. Deleted vectors stay in the graph as routing nodes
    but are never returned.
    """

    name = "python"

    def __init__(self, store: VectorStore, m: int = 16, ef_construction: int = 200,
                 seed: Optional[int] = None):
        self.store = store
        self.m = max(2, int(m))
        self.m0 = 2 * self.m
        self.ef_construction = max(int(ef_construction), self.m)
        self._ml = 1.0 / math.log(self.m)
        self._rng = random.Random(seed)
        self.levels: List[int] = []
        self.links: List[Optional[List[List[int]]]] = []
        self.entry = -1
        self.max_level = -1
        self.upto = 0
        self.count = 0

    # Distances --------------------------------------------------------- #

    def _dist(self, query: np.ndarray, labels: Sequence[int]) -> np.ndarray:
        idx = np.fromiter(labels, dtype=np.int64, count=len(labels))
        return raw_distances(self.store.metric, query, self.store.decode(idx), self.store._sqnorms[idx])

    # Building ---------------------------------------------------------- #

    def add_until(self, n: int) -> int:
        """Link every label in ``[upto, n)`` into the graph. Returns how many were added."""
        added = 0
        if n > len(self.levels):
            extra = n - len(self.levels)
            self.levels.extend([-1] * extra)
            self.links.extend([None] * extra)
        deleted = self.store.deleted
        for label in range(self.upto, n):
            if not deleted[label]:
                self._insert(label)
                added += 1
        self.upto = max(self.upto, n)
        return added

    def mark_deleted(self, label: int) -> None:
        # Tombstones live in the store; nothing to do in the graph.
        return None

    def _random_level(self) -> int:
        return int(-math.log(1.0 - self._rng.random()) * self._ml)

    def _insert(self, label: int) -> None:
        query = self.store.decode_one(label)
        level = self._random_level()
        self.levels[label] = level
        self.links[label] = [[] for _ in range(level + 1)]
        self.count += 1

        if self.entry < 0:
            self.entry = label
            self.max_level = level
            return

        ep = self.entry
        ep_dist = float(self._dist(query, [ep])[0])
        for lvl in range(self.max_level, level, -1):
            ep, ep_dist = self._greedy(query, ep, ep_dist, lvl)

        entry_points = [(ep_dist, ep)]
        for lvl in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(query, entry_points, self.ef_construction, lvl)
            selected = self._select(candidates, self.m)
            self.links[label][lvl] = [n for _, n in selected]
            max_links = self.m0 if lvl == 0 else self.m
            slack = max(2, max_links // 4)
            for _, neighbour in selected:
                nlinks = self.links[neighbour][lvl]
                nlinks.append(label)
                # Prune with a little slack so the heuristic runs a fraction as often.
                if len(nlinks) > max_links + slack:
                    nvec = self.store.decode_one(neighbour)
                    dists = self._dist(nvec, nlinks)
                    order = sorted(zip(dists.tolist(), nlinks))
                    self.links[neighbour][lvl] = [n for _, n in self._select(order, max_links)]
            entry_points = candidates

        if level > self.max_level:
            self.max_level = level
            self.entry = label

    def _select(self, candidates: List[Tuple[float, int]], m: int) -> List[Tuple[float, int]]:
        """Neighbour-selection heuristic (Algorithm 4) with pruned-connection backfill."""
        if len(candidates) <= m:
            return list(candidates)
        labels = np.fromiter((c for _, c in candidates), dtype=np.int64, count=len(candidates))
        between = pairwise_distances(self.store.metric, self.store.decode(labels)).tolist()
        selected: List[int] = []
        discarded: List[int] = []
        for i, (dist, _) in enumerate(candidates):
            if len(selected) >= m:
                break
            row = between[i]
            if any(row[j] < dist for j in selected):
                discarded.append(i)
            else:
                selected.append(i)
        for i in discarded:
            if len(selected) >= m:
                break
            selected.append(i)
        return [candidates[i] for i in selected]

    # Searching --------------------------------------------------------- #

    def _greedy(self, query: np.ndarray, ep: int, ep_dist: float, lvl: int) -> Tuple[int, float]:
        improved = True
        while improved:
            improved = False
            neighbours = self.links[ep][lvl]
            if not neighbours:
                break
            dists = self._dist(query, neighbours)
            best = int(np.argmin(dists))
            if dists[best] < ep_dist:
                ep_dist = float(dists[best])
                ep = neighbours[best]
                improved = True
        return ep, ep_dist

    def _search_layer(self, query: np.ndarray, entry_points: List[Tuple[float, int]], ef: int,
                      lvl: int, eligible: Optional[np.ndarray] = None) -> List[Tuple[float, int]]:
        visited = {label for _, label in entry_points}
        candidates = list(entry_points)
        heapq.heapify(candidates)
        results: List[Tuple[float, int]] = []
        for dist, label in entry_points:
            if eligible is None or eligible[label]:
                heapq.heappush(results, (-dist, label))
        while len(results) > ef:
            heapq.heappop(results)

        while candidates:
            dist, current = heapq.heappop(candidates)
            if len(results) >= ef and dist > -results[0][0]:
                break
            neighbours = [n for n in self.links[current][lvl] if n not in visited]
            if not neighbours:
                continue
            visited.update(neighbours)
            dists = self._dist(query, neighbours)
            bound = -results[0][0] if len(results) >= ef else math.inf
            for d, n in zip(dists.tolist(), neighbours):
                if d < bound or len(results) < ef:
                    heapq.heappush(candidates, (d, n))
                    if eligible is None or eligible[n]:
                        heapq.heappush(results, (-d, n))
                        if len(results) > ef:
                            heapq.heappop(results)
                        bound = -results[0][0] if len(results) >= ef else math.inf
        return sorted((-d, label) for d, label in results)

    def knn(self, query: np.ndarray, k: int, ef: int,
            eligible: Optional[np.ndarray] = None) -> List[Tuple[int, float]]:
        if self.entry < 0 or k <= 0:
            return []
        if eligible is None and self.store.deleted_count:
            eligible = ~self.store.deleted
        ep = self.entry
        ep_dist = float(self._dist(query, [ep])[0])
        for lvl in range(self.max_level, 0, -1):
            ep, ep_dist = self._greedy(query, ep, ep_dist, lvl)
        found = self._search_layer(query, [(ep_dist, ep)], max(ef, k), 0, eligible)
        return [(label, dist) for dist, label in found[:k]]

    # Persistence ------------------------------------------------------- #

    def state(self) -> Dict[str, Any]:
        n = self.upto
        levels = np.asarray(self.levels[:n], dtype=np.int16)
        state: Dict[str, Any] = {
            "backend": self.name,
            "entry": self.entry,
            "max_level": self.max_level,
            "upto": n,
            "levels": levels,
        }
        for lvl in range(self.max_level + 1):
            nodes = [label for label in range(n) if self.levels[label] >= lvl]
            offsets = np.zeros(len(nodes) + 1, dtype=np.int64)
            data: List[int] = []
            for i, label in enumerate(nodes):
                data.extend(self.links[label][lvl])
                offsets[i + 1] = len(data)
            state[f"l{lvl}_nodes"] = np.asarray(nodes, dtype=np.int64)
            state[f"l{lvl}_offsets"] = offsets
            state[f"l{lvl}_data"] = np.asarray(data, dtype=np.int64)
        return state

    @classmethod
    def from_state(cls, store: VectorStore, state: Dict[str, Any], m: int,
                   ef_construction: int, seed: Optional[int] = None) -> "PythonHNSWGraph":
        graph = cls(store, m, ef_construction, seed)
        n = int(state["upto"])
        levels = np.asarray(state["levels"]).astype(int).tolist()
        if len(levels) != n:
            raise ValueError("HNSW graph state is inconsistent (levels length)")
        graph.levels = levels
        graph.links = [None if lv < 0 else [[] for _ in range(lv + 1)] for lv in levels]
        graph.entry = int(state["entry"])
        graph.max_level = int(state["max_level"])
        graph.upto = n
        graph.count = sum(1 for lv in levels if lv >= 0)
        for lvl in range(graph.max_level + 1):
            nodes = np.asarray(state[f"l{lvl}_nodes"]).tolist()
            offsets = np.asarray(state[f"l{lvl}_offsets"]).tolist()
            data = np.asarray(state[f"l{lvl}_data"]).tolist()
            for i, label in enumerate(nodes):
                if label >= n or graph.levels[label] < lvl:
                    raise ValueError("HNSW graph state is inconsistent (node level)")
                links = data[offsets[i]:offsets[i + 1]]
                if any(x < 0 or x >= n for x in links):
                    raise ValueError("HNSW graph state references unknown nodes")
                graph.links[label][lvl] = links
        if n and not (0 <= graph.entry < n):
            raise ValueError("HNSW graph state has an invalid entry point")
        return graph


class HnswlibGraph:
    """HNSW graph backed by the optional ``hnswlib`` C++ library."""

    name = "hnswlib"
    supported_metrics = ("cosine", "dot", "euclidean")

    def __init__(self, store: VectorStore, m: int = 16, ef_construction: int = 200,
                 seed: Optional[int] = None):
        if not HNSWLIB_AVAILABLE:
            raise ImportError("hnswlib is not installed. Install with: pip install octanedb[fast]")
        if store.metric not in self.supported_metrics:
            raise ValueError(f"hnswlib backend does not support metric '{store.metric}'")
        self.store = store
        self.m = int(m)
        self.ef_construction = int(ef_construction)
        self.seed = 100 if seed is None else int(seed)
        self._space = "l2" if store.metric == "euclidean" else "ip"
        self.index = hnswlib.Index(space=self._space, dim=store.dimension)
        self._capacity = 1024
        self.index.init_index(max_elements=self._capacity, ef_construction=self.ef_construction,
                              M=self.m, random_seed=self.seed)
        self.upto = 0
        self.count = 0
        self._deleted_in_graph = 0
        self._in_graph = set()

    def add_until(self, n: int) -> int:
        deleted = self.store.deleted
        labels = [label for label in range(self.upto, n) if not deleted[label]]
        if labels:
            needed = self.count + len(labels)
            if needed > self._capacity:
                self._capacity = max(needed, int(self._capacity * 1.5))
                self.index.resize_index(self._capacity)
            self.index.add_items(self.store.decode(np.asarray(labels)), np.asarray(labels))
            self._in_graph.update(labels)
            self.count += len(labels)
        self.upto = max(self.upto, n)
        return len(labels)

    def mark_deleted(self, label: int) -> None:
        if label in self._in_graph:
            try:
                self.index.mark_deleted(int(label))
                self._deleted_in_graph += 1
            except RuntimeError:
                pass

    def _convert(self, dists: np.ndarray) -> np.ndarray:
        if self.store.metric == "euclidean":
            return np.sqrt(np.maximum(dists, 0.0))
        if self.store.metric == "dot":
            return dists - 1.0
        return dists

    def knn(self, query: np.ndarray, k: int, ef: int,
            eligible: Optional[np.ndarray] = None) -> List[Tuple[int, float]]:
        alive = self.count - self._deleted_in_graph
        k = min(k, alive)
        if k <= 0:
            return []
        self.index.set_ef(max(ef, k))
        filter_fn = None
        if eligible is not None:
            filter_fn = lambda label: bool(eligible[label])  # noqa: E731
        while k > 0:
            try:
                labels, dists = self.index.knn_query(query.reshape(1, -1), k=k, num_threads=1,
                                                     filter=filter_fn)
                break
            except RuntimeError:
                # Fewer eligible elements than k; retry with a smaller k.
                k //= 2
        else:
            return []
        dists = self._convert(dists[0].astype(np.float32))
        return [(int(label), float(d)) for label, d in zip(labels[0], dists)]

    def state(self) -> Dict[str, Any]:
        fd, path = tempfile.mkstemp(suffix=".hnsw")
        os.close(fd)
        try:
            self.index.save_index(path)
            with open(path, "rb") as fh:
                blob = np.frombuffer(fh.read(), dtype=np.uint8)
        finally:
            os.unlink(path)
        return {
            "backend": self.name,
            "upto": self.upto,
            "blob": blob,
            "in_graph": np.asarray(sorted(self._in_graph), dtype=np.int64),
            "deleted_in_graph": self._deleted_in_graph,
            "capacity": self._capacity,
        }

    @classmethod
    def from_state(cls, store: VectorStore, state: Dict[str, Any], m: int,
                   ef_construction: int, seed: Optional[int] = None) -> "HnswlibGraph":
        graph = cls(store, m, ef_construction, seed)
        fd, path = tempfile.mkstemp(suffix=".hnsw")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(np.asarray(state["blob"], dtype=np.uint8).tobytes())
            graph._capacity = max(int(state.get("capacity", 1024)), 1024)
            graph.index.load_index(path, max_elements=graph._capacity)
        finally:
            os.unlink(path)
        graph.upto = int(state["upto"])
        graph._in_graph = set(np.asarray(state["in_graph"]).tolist())
        graph.count = len(graph._in_graph)
        graph._deleted_in_graph = int(state.get("deleted_in_graph", 0))
        return graph


GRAPH_BACKENDS = {"python": PythonHNSWGraph, "hnswlib": HnswlibGraph}


def resolve_backend(backend: Optional[str], metric: str) -> str:
    """Pick the graph backend: ``auto`` prefers hnswlib when installed and compatible."""
    backend = (backend or "auto").lower()
    if backend == "auto":
        if HNSWLIB_AVAILABLE and metric in HnswlibGraph.supported_metrics:
            return "hnswlib"
        return "python"
    if backend not in GRAPH_BACKENDS:
        raise ValueError(f"Unknown index backend '{backend}'. Use 'auto', 'python' or 'hnswlib'.")
    if backend == "hnswlib":
        if not HNSWLIB_AVAILABLE:
            raise ImportError("hnswlib is not installed. Install with: pip install octanedb[fast]")
        if metric not in HnswlibGraph.supported_metrics:
            raise ValueError(f"hnswlib backend does not support metric '{metric}'")
    return backend


def exact_knn(store: VectorStore, query: np.ndarray, k: int,
              labels: Optional[np.ndarray] = None) -> List[Tuple[int, float]]:
    """Exact top-k over ``labels`` (or all active vectors)."""
    if labels is None:
        labels = store.active_labels()
    if len(labels) == 0 or k <= 0:
        return []
    dists = store.distances(query, labels)
    k = min(k, len(labels))
    if k < len(labels):
        part = np.argpartition(dists, k - 1)[:k]
    else:
        part = np.arange(len(labels))
    order = part[np.argsort(dists[part], kind="stable")]
    return [(int(labels[i]), float(dists[i])) for i in order]


# ---------------------------------------------------------------------- #
# Standalone index classes (original public API)
# ---------------------------------------------------------------------- #


class _StandaloneIndex:
    """Shared plumbing: external IDs <-> store labels."""

    def __init__(self, dimension: int, distance_metric: str, quantization: Optional[str] = None):
        self.dimension = int(dimension)
        self.distance_metric = normalize_metric(distance_metric)
        self._store = VectorStore(self.dimension, self.distance_metric, quantization)
        self._ids: List[Any] = []
        self._label_of: Dict[Any, int] = {}

    def _add(self, vectors: Any, vector_ids: Optional[Sequence[Any]]) -> np.ndarray:
        arr = self._store.check_vectors(vectors)
        if vector_ids is None:
            vector_ids = list(range(len(self._ids), len(self._ids) + len(arr)))
        vector_ids = list(vector_ids)
        if len(vector_ids) != len(arr):
            raise ValueError("Number of IDs must match number of vectors")
        for vid in vector_ids:
            if vid in self._label_of and not self._store.deleted[self._label_of[vid]]:
                raise ValueError(f"Vector ID {vid} already exists")
        labels = self._store.append(arr)
        for vid, label in zip(vector_ids, labels.tolist()):
            if vid in self._label_of:
                self._store.mark_deleted(self._label_of[vid])
            self._ids.append(vid)
            self._label_of[vid] = label
        return labels

    def delete(self, vector_id: Any) -> None:
        label = self._label_of.pop(vector_id, None)
        if label is None:
            raise KeyError(f"Vector ID {vector_id} not found")
        self._store.mark_deleted(label)

    def __len__(self) -> int:
        return self._store.active_count

    def search_batch(self, queries: np.ndarray, k: int) -> List[List[Tuple[Any, float]]]:
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        return [self.search(q, k) for q in queries]


class HNSWIndex(_StandaloneIndex):
    """
    Hierarchical Navigable Small World index.

    ``build()`` and ``add()`` link vectors into the graph incrementally; there
    is no full rebuild when more vectors arrive.
    """

    def __init__(self, dimension: int, m: int = 16, ef_construction: int = 200,
                 ef_search: int = 100, max_elements: int = 1000000,
                 distance_metric: str = "cosine", backend: str = "auto",
                 quantization: Optional[str] = None, seed: Optional[int] = None):
        super().__init__(dimension, distance_metric, quantization)
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.max_elements = max_elements
        self.backend = resolve_backend(backend, self.distance_metric)
        self._graph = GRAPH_BACKENDS[self.backend](self._store, m, ef_construction, seed)

    def build(self, vectors: np.ndarray, vector_ids: Optional[List[Any]] = None) -> None:
        """Index ``vectors`` (replacing any previous contents)."""
        self.__init__(self.dimension, self.m, self.ef_construction, self.ef_search,
                      self.max_elements, self.distance_metric, self.backend,
                      self._store.quantization)
        self.add(vectors, vector_ids)

    def add(self, vectors: np.ndarray, vector_ids: Optional[List[Any]] = None) -> None:
        """Add vectors to the existing graph."""
        start = time.time()
        self._add(vectors, vector_ids)
        self._graph.add_until(self._store.size)
        logger.debug("HNSW add of %d vectors took %.4fs", len(vectors), time.time() - start)

    def delete(self, vector_id: Any) -> None:
        label = self._label_of.get(vector_id)
        super().delete(vector_id)
        if label is not None:
            self._graph.mark_deleted(label)

    def search(self, query: np.ndarray, k: int, ef: Optional[int] = None) -> List[Tuple[Any, float]]:
        if self._store.active_count == 0:
            return []
        q = self._store.prepare_query(query)
        found = self._graph.knn(q, k, ef or self.ef_search)
        return [(self._ids[label], dist) for label, dist in found]

    def optimize(self) -> None:
        """Kept for API compatibility; the graph is maintained incrementally."""
        return None

    def get_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "index_type": "hnsw",
            "backend": self.backend,
            "dimension": self.dimension,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "max_elements": self.max_elements,
            "distance_metric": self.distance_metric,
            "num_vectors": self._store.active_count,
        }
        if isinstance(self._graph, PythonHNSWGraph):
            stats["num_layers"] = self._graph.max_level + 1
            stats["entry_point"] = self._graph.entry
            level0 = [len(links[0]) for links in self._graph.links if links]
            stats["avg_connections"] = float(np.mean(level0)) if level0 else 0.0
        return stats


class FlatIndex(_StandaloneIndex):
    """Exact (brute-force) index using vectorised NumPy distance computation."""

    def __init__(self, dimension: int, distance_metric: str = "cosine",
                 quantization: Optional[str] = None):
        super().__init__(dimension, distance_metric, quantization)

    def build(self, vectors: np.ndarray, vector_ids: Optional[List[Any]] = None) -> None:
        self.__init__(self.dimension, self.distance_metric, self._store.quantization)
        self._add(vectors, vector_ids)

    def add(self, vectors: np.ndarray, vector_ids: Optional[List[Any]] = None) -> None:
        self._add(vectors, vector_ids)

    def search(self, query: np.ndarray, k: int) -> List[Tuple[Any, float]]:
        if self._store.active_count == 0:
            return []
        q = self._store.prepare_query(query)
        return [(self._ids[label], dist) for label, dist in exact_knn(self._store, q, k)]

    def optimize(self) -> None:
        return None

    def get_stats(self) -> Dict[str, Any]:
        return {
            "index_type": "flat",
            "dimension": self.dimension,
            "distance_metric": self.distance_metric,
            "num_vectors": self._store.active_count,
        }
