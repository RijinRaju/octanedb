"""
OctaneDB - a lightweight, fully local vector database.

* Incremental HNSW indexing (pure Python, or hnswlib when installed)
* Built-in text embeddings that load lazily and work offline
* Metadata filters applied during the search, as dicts or readable strings
* Keyword (BM25) and hybrid search, plus optional local reranking
* Crash-safe persistence: write-ahead log, atomic checksummed snapshots,
  file locking, verify/repair tools
* A ChromaDB-compatible API and importer
"""

from ._version import __version__
from .collection import Collection, EmbeddingMismatchError
from .core import OctaneDB
from .embeddings import (
    ChromaCompatibleEmbedder,
    CrossEncoderReranker,
    EmbeddingError,
    FunctionEmbedder,
    TextEmbedder,
    clear_model_cache,
    embed_texts,
    pull_model,
)
from .filters import FilterError, compile_filter, parse_filter_string
from .index import FlatIndex, HNSWIndex, VectorStore
from .locking import DatabaseLockedError
from .query import QueryEngine
from .storage import CorruptDatabaseError, StorageManager, repair_database, verify_database
from .text_index import BM25Index, reciprocal_rank_fusion
from .utils import VectorUtils

__author__ = "Rijin"

__all__ = [
    "__version__",
    "OctaneDB",
    "Collection",
    "HNSWIndex",
    "FlatIndex",
    "VectorStore",
    "StorageManager",
    "QueryEngine",
    "VectorUtils",
    "TextEmbedder",
    "FunctionEmbedder",
    "CrossEncoderReranker",
    "ChromaCompatibleEmbedder",
    "embed_texts",
    "pull_model",
    "clear_model_cache",
    "BM25Index",
    "reciprocal_rank_fusion",
    "compile_filter",
    "parse_filter_string",
    "verify_database",
    "repair_database",
    "FilterError",
    "EmbeddingError",
    "EmbeddingMismatchError",
    "DatabaseLockedError",
    "CorruptDatabaseError",
]
