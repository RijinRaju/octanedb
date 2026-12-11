"""
ChromaDB-style clients for OctaneDB.

Most ChromaDB code runs unchanged after swapping the import::

    import octanedb.compat as chromadb

    client = chromadb.PersistentClient(path="./db")
    collection = client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
    collection.add(ids=["a", "b"], documents=["apples", "bananas"])
    collection.query(query_texts=["fruit"], n_results=2, where={"source": "notes"})

Differences worth knowing: the client must be closed (``client.close()`` or a
``with`` block) to release the database lock, filters also accept implicit AND
and dot paths, and unknown filter operators raise instead of being ignored.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .collection import Collection
from .core import OctaneDB
from .embeddings import DEFAULT_MODEL

__all__ = ["PersistentClient", "EphemeralClient", "Client"]


class _Client:
    def __init__(self, db: OctaneDB, default_model: Optional[str]):
        self._db = db
        self._default_model = default_model

    def _options(self, embedding_function: Any, metadata: Optional[Dict[str, Any]],
                 extra: Dict[str, Any]) -> Dict[str, Any]:
        options: Dict[str, Any] = dict(extra)
        if metadata:
            options["metadata"] = metadata
        if embedding_function is not None:
            options["embedding_function"] = embedding_function
            options["embedding_model"] = None
        elif "embedding_model" not in options:
            options["embedding_model"] = self._default_model
        return options

    def create_collection(self, name: str, metadata: Optional[Dict[str, Any]] = None,
                          embedding_function: Any = None, get_or_create: bool = False,
                          **kwargs: Any) -> Collection:
        kwargs.pop("configuration", None)
        if get_or_create:
            return self.get_or_create_collection(name, metadata, embedding_function, **kwargs)
        return self._db.create_collection(name, **self._options(embedding_function, metadata, kwargs))

    def get_collection(self, name: str, embedding_function: Any = None, **_: Any) -> Collection:
        return self._db.get_collection(name, embedding_function=embedding_function)

    def get_or_create_collection(self, name: str, metadata: Optional[Dict[str, Any]] = None,
                                 embedding_function: Any = None, **kwargs: Any) -> Collection:
        kwargs.pop("configuration", None)
        if name in self._db:
            return self._db.get_collection(name, embedding_function=embedding_function)
        return self._db.create_collection(name, **self._options(embedding_function, metadata, kwargs))

    def delete_collection(self, name: str) -> None:
        if not self._db.delete_collection(name):
            raise ValueError(f"Collection {name} does not exist.")

    def list_collections(self) -> List[str]:
        return self._db.list_collections()

    def count_collections(self) -> int:
        return len(self._db.list_collections())

    def heartbeat(self) -> int:
        import time

        return int(time.time() * 1e9)

    def reset(self) -> bool:
        self._db.reset()
        return True

    def persist(self) -> None:
        if self._db.is_persistent:
            self._db.save()

    def close(self) -> None:
        self._db.close()

    @property
    def database(self) -> OctaneDB:
        """The underlying :class:`OctaneDB`."""
        return self._db

    def __enter__(self) -> "_Client":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class PersistentClient(_Client):
    """A client whose data lives in ``path`` and survives restarts."""

    def __init__(self, path: Union[str, Path] = "./chroma", settings: Any = None,
                 embedding_model: Optional[str] = DEFAULT_MODEL, **options: Any):
        super().__init__(OctaneDB(storage_path=path, **options), embedding_model)


class EphemeralClient(_Client):
    """An in-memory client."""

    def __init__(self, settings: Any = None, embedding_model: Optional[str] = DEFAULT_MODEL,
                 **options: Any):
        super().__init__(OctaneDB(**options), embedding_model)


Client = EphemeralClient
