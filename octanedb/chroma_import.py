"""
Import collections from a ChromaDB persistent directory.

Uses the installed ``chromadb`` package to read the source (so it works across
ChromaDB storage versions) and copies ids, embeddings, documents and metadata.
Embeddings are copied as-is, so nothing is re-embedded.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_SPACE_TO_METRIC = {"cosine": "cosine", "l2": "euclidean", "ip": "dot"}


def _collection_names(client: Any) -> List[str]:
    names = []
    for item in client.list_collections():
        names.append(item if isinstance(item, str) else item.name)
    return names


def import_from_chroma(chroma_path: str, db: Any, collections: Optional[Sequence[str]] = None,
                       batch_size: int = 1000, embedding_model: Optional[str] = None,
                       overwrite: bool = False) -> Dict[str, int]:
    """
    Copy ChromaDB collections into ``db`` (an :class:`~octanedb.OctaneDB`).

    Args:
        chroma_path: ChromaDB ``PersistentClient`` directory.
        collections: Names to import (default: all).
        batch_size: Records fetched per request.
        embedding_model: Model to attach for future text queries. ChromaDB's
            default embedding function is ``all-MiniLM-L6-v2``.
        overwrite: Replace collections that already exist in ``db``.

    Returns:
        ``{collection_name: records_imported}``
    """
    try:
        import chromadb  # type: ignore
    except ImportError as exc:
        raise ImportError("Importing from ChromaDB needs `pip install chromadb`") from exc

    client = chromadb.PersistentClient(path=str(chroma_path))
    names = list(collections) if collections else _collection_names(client)
    summary: Dict[str, int] = {}
    for name in names:
        source = client.get_collection(name)
        metadata = dict(getattr(source, "metadata", None) or {})
        metric = _SPACE_TO_METRIC.get(str(metadata.get("hnsw:space", "l2")).lower(), "euclidean")
        if name in db:
            if not overwrite:
                raise ValueError(f"Collection '{name}' already exists; pass overwrite=True to replace it")
            db.delete_collection(name)
        total = source.count()
        target = None
        copied = 0
        offset = 0
        while offset < total:
            batch = source.get(include=["embeddings", "documents", "metadatas"],
                               limit=batch_size, offset=offset)
            ids = list(batch["ids"])
            if not ids:
                break
            vectors = np.asarray(batch["embeddings"], dtype=np.float32)
            if target is None:
                options: Dict[str, Any] = {"dimension": int(vectors.shape[1]),
                                           "distance_metric": metric,
                                           "metadata": {k: v for k, v in metadata.items()
                                                        if not str(k).startswith("hnsw:")}}
                if embedding_model is not None:
                    options["embedding_model"] = embedding_model
                else:
                    options["embedding_model"] = None
                target = db.create_collection(name, **options)
            documents = batch.get("documents")
            metadatas = [dict(m) if m else {} for m in (batch.get("metadatas") or [None] * len(ids))]
            target.upsert(ids=ids, embeddings=vectors, metadatas=metadatas,
                          documents=list(documents) if documents is not None else None)
            copied += len(ids)
            offset += len(ids)
        if target is None:
            options = {"distance_metric": metric, "embedding_model": embedding_model}
            target = db.create_collection(name, **options)
        summary[name] = copied
        logger.info("Imported %d records from ChromaDB collection '%s'", copied, name)
    return summary
