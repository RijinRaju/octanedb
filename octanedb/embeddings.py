"""
Built-in text embedding and reranking for OctaneDB.

* Models are loaded lazily, the first time text actually needs embedding,
  so opening a database is fast and works without network access.
* Loaded models are shared between collections through a small cache.
* ``offline=True`` (or ``OCTANEDB_OFFLINE=1`` / ``HF_HUB_OFFLINE=1``) never
  touches the network and gives a clear error if a model is not cached. Use
  :func:`pull_model` or ``octanedb models pull <name>`` to download ahead of time.
* Any callable ``fn(list_of_texts) -> vectors`` can be used as an embedding
  function, including ChromaDB embedding functions.
* ``backend="onnx"`` runs models through ONNX Runtime (sentence-transformers
  >= 3.2 with ``pip install octanedb[onnx]``), without PyTorch at inference.
"""

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Known dimensions let a collection learn its dimension without loading the model.
KNOWN_MODEL_DIMENSIONS = {
    "all-MiniLM-L6-v2": 384,
    "all-MiniLM-L12-v2": 384,
    "paraphrase-MiniLM-L6-v2": 384,
    "multi-qa-MiniLM-L6-cos-v1": 384,
    "all-mpnet-base-v2": 768,
    "multi-qa-mpnet-base-dot-v1": 768,
    "paraphrase-multilingual-MiniLM-L12-v2": 384,
    "distiluse-base-multilingual-cased-v2": 512,
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "nomic-ai/nomic-embed-text-v1.5": 768,
}


class EmbeddingError(RuntimeError):
    """Raised when an embedding model cannot be loaded or used."""


def _sentence_transformers():
    try:
        import sentence_transformers  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "sentence-transformers is required for built-in text embeddings. "
            "Install with: pip install sentence-transformers"
        ) from exc
    return sentence_transformers


def offline_mode(offline: Optional[bool] = None) -> bool:
    """Resolve the offline flag from the argument or the environment."""
    if offline is not None:
        return bool(offline)
    for var in ("OCTANEDB_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(var, "").strip().lower() in ("1", "true", "yes", "on"):
            return True
    return False


def _default_device() -> str:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _network_defaults() -> None:
    # Fail fast instead of hanging forever when the model hub is unreachable.
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")


class TextEmbedder:
    """
    Text embedding generator backed by sentence-transformers.

    Args:
        model_name: Model name on the Hugging Face hub, or a local directory.
        device: ``"cpu"``, ``"cuda"``, ``"mps"`` or None for auto-detection.
        normalize_embeddings: L2-normalise output vectors.
        backend: ``"torch"`` (default), ``"onnx"`` or ``"openvino"``.
        offline: Never download; load from the local cache only.
        cache_folder: Where models are cached.
        **kwargs: Passed through to ``SentenceTransformer``.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None,
                 normalize_embeddings: bool = True, backend: Optional[str] = None,
                 offline: Optional[bool] = None, cache_folder: Optional[str] = None,
                 **kwargs: Any):
        st = _sentence_transformers()
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.backend = backend
        self.offline = offline_mode(offline)
        self.cache_folder = cache_folder or os.environ.get("OCTANEDB_MODEL_CACHE")
        self.device = device or _default_device()
        self._load_kwargs = dict(kwargs)
        self.model = self._load(st.SentenceTransformer, model_name)
        self.dimension = int(self.model.get_sentence_embedding_dimension()
                             or self.model.encode(["dimension probe"]).shape[-1])
        self._stats = {"embeddings_generated": 0, "total_tokens": 0, "total_time": 0.0}
        logger.info("Loaded embedding model %s (dimension %d, device %s)",
                    model_name, self.dimension, self.device)

    def _load(self, factory: Callable[..., Any], model_name: str) -> Any:
        _network_defaults()
        kwargs = dict(self._load_kwargs)
        kwargs["device"] = self.device
        if self.cache_folder:
            kwargs["cache_folder"] = self.cache_folder
        if self.backend:
            kwargs["backend"] = self.backend
        if self.offline and not os.path.isdir(model_name):
            kwargs["local_files_only"] = True
        try:
            return factory(model_name, **kwargs)
        except TypeError as exc:
            # Older sentence-transformers without backend/local_files_only support.
            if "backend" in kwargs or "local_files_only" in kwargs:
                if kwargs.pop("backend", None):
                    raise EmbeddingError(
                        f"backend='{self.backend}' needs sentence-transformers>=3.2"
                    ) from exc
                if kwargs.pop("local_files_only", None):
                    os.environ["HF_HUB_OFFLINE"] = "1"
                return factory(model_name, **kwargs)
            raise
        except Exception as exc:
            hint = (
                f"Model '{model_name}' is not in the local cache. Download it once with "
                f"`octanedb models pull {model_name}` (or pass offline=False)."
                if self.offline
                else f"Could not load model '{model_name}'. If this machine is offline, "
                f"copy the model locally and pass its directory, or pull it with "
                f"`octanedb models pull {model_name}` on a connected machine."
            )
            raise EmbeddingError(f"{hint} Cause: {exc}") from exc

    def embed_texts(self, texts: Union[str, Sequence[str]], batch_size: int = 32,
                    show_progress_bar: bool = False) -> np.ndarray:
        """Embed one or more texts; returns an (n, dimension) float32 array."""
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        start = time.time()
        embeddings = self.model.encode(texts, batch_size=batch_size,
                                       show_progress_bar=show_progress_bar,
                                       normalize_embeddings=self.normalize_embeddings,
                                       convert_to_numpy=True)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        self._stats["embeddings_generated"] += len(texts)
        self._stats["total_tokens"] += sum(len(t.split()) for t in texts)
        self._stats["total_time"] += time.time() - start
        return embeddings

    def __call__(self, input: Sequence[str]) -> np.ndarray:  # noqa: A002 - ChromaDB signature
        return self.embed_texts(list(input))

    def embed_single(self, text: str) -> np.ndarray:
        return self.embed_texts([text])

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "device": self.device,
            "backend": self.backend or "torch",
            "offline": self.offline,
            "normalize_embeddings": self.normalize_embeddings,
            "stats": self._stats.copy(),
        }

    def change_model(self, model_name: str, **kwargs: Any) -> None:
        st = _sentence_transformers()
        self._load_kwargs.update(kwargs)
        self.model = self._load(st.SentenceTransformer, model_name)
        self.model_name = model_name
        self.dimension = int(self.model.get_sentence_embedding_dimension())

    @staticmethod
    def get_available_models() -> List[str]:
        """A short list of well-tested sentence-transformers models."""
        return list(KNOWN_MODEL_DIMENSIONS)


class FunctionEmbedder:
    """
    Wrap any callable ``fn(texts) -> vectors`` as an embedder.

    Works with ChromaDB embedding functions (``__call__(self, input)``), OpenAI /
    Ollama wrappers or plain functions. The dimension is discovered on first use
    unless given.
    """

    def __init__(self, fn: Callable[[List[str]], Any], name: Optional[str] = None,
                 dimension: Optional[int] = None):
        if not callable(fn):
            raise TypeError("embedding_function must be callable")
        self.fn = fn
        self.model_name = name or getattr(fn, "name", None) or getattr(fn, "__name__", None) \
            or type(fn).__name__
        if callable(self.model_name):
            try:
                self.model_name = self.model_name()
            except Exception:
                self.model_name = type(fn).__name__
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._dimension = int(self.embed_texts(["dimension probe"]).shape[1])
        return self._dimension

    def embed_texts(self, texts: Union[str, Sequence[str]], batch_size: int = 32,
                    show_progress_bar: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts:
            return np.zeros((0, self._dimension or 0), dtype=np.float32)
        out: List[np.ndarray] = []
        for start in range(0, len(texts), max(1, batch_size)):
            chunk = texts[start:start + batch_size]
            vectors = np.asarray(self.fn(chunk), dtype=np.float32)
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            if vectors.shape[0] != len(chunk):
                raise EmbeddingError(
                    f"Embedding function returned {vectors.shape[0]} vectors for {len(chunk)} texts"
                )
            out.append(vectors)
        result = np.vstack(out)
        if self._dimension is None:
            self._dimension = int(result.shape[1])
        return result

    def __call__(self, input: Sequence[str]) -> np.ndarray:  # noqa: A002
        return self.embed_texts(list(input))

    def get_model_info(self) -> Dict[str, Any]:
        return {"model_name": self.model_name, "dimension": self._dimension, "kind": "custom"}


# --------------------------------------------------------------------------- #
# Shared model cache
# --------------------------------------------------------------------------- #

_CACHE_LOCK = threading.Lock()
_EMBEDDER_CACHE: Dict[tuple, TextEmbedder] = {}
_RERANKER_CACHE: Dict[tuple, "CrossEncoderReranker"] = {}


def _cache_key(name: str, options: Dict[str, Any]) -> tuple:
    return (name,) + tuple(sorted((k, repr(v)) for k, v in options.items()))


def get_embedder(model_name: str = DEFAULT_MODEL, **options: Any) -> TextEmbedder:
    """Return a shared :class:`TextEmbedder`, loading the model only once per process."""
    key = _cache_key(model_name, options)
    with _CACHE_LOCK:
        embedder = _EMBEDDER_CACHE.get(key)
        if embedder is None:
            embedder = TextEmbedder(model_name, **options)
            _EMBEDDER_CACHE[key] = embedder
        return embedder


def clear_model_cache() -> None:
    """Drop all cached embedding and reranker models (frees their memory)."""
    with _CACHE_LOCK:
        _EMBEDDER_CACHE.clear()
        _RERANKER_CACHE.clear()


def pull_model(model_name: str = DEFAULT_MODEL, cache_folder: Optional[str] = None,
               reranker: bool = False, backend: Optional[str] = None) -> Dict[str, Any]:
    """
    Download a model into the local cache so it can be used offline later.

    Returns basic information about the downloaded model.
    """
    st = _sentence_transformers()
    _network_defaults()
    kwargs: Dict[str, Any] = {"device": "cpu"}
    if cache_folder:
        kwargs["cache_folder"] = cache_folder
    if backend:
        kwargs["backend"] = backend
    if reranker:
        model = st.CrossEncoder(model_name, **{k: v for k, v in kwargs.items()
                                               if k != "cache_folder"})
        return {"model_name": model_name, "kind": "reranker"}
    model = st.SentenceTransformer(model_name, **kwargs)
    return {
        "model_name": model_name,
        "kind": "embedding",
        "dimension": int(model.get_sentence_embedding_dimension()),
    }


def list_cached_models() -> List[Dict[str, Any]]:
    """List models present in the local Hugging Face cache."""
    try:
        from huggingface_hub import scan_cache_dir  # type: ignore
    except ImportError:
        return []
    try:
        info = scan_cache_dir()
    except Exception:
        return []
    models = []
    for repo in info.repos:
        if repo.repo_type == "model":
            models.append({"model_name": repo.repo_id, "size_bytes": repo.size_on_disk})
    return sorted(models, key=lambda m: m["model_name"])


def resolve_embedder(embedding_function: Any = None, embedding_model: Optional[str] = None,
                     **options: Any) -> Optional[Any]:
    """Build an embedder from a callable, an embedder instance or a model name."""
    if embedding_function is not None:
        if hasattr(embedding_function, "embed_texts") and hasattr(embedding_function, "dimension"):
            return embedding_function
        return FunctionEmbedder(embedding_function)
    if embedding_model:
        return get_embedder(embedding_model, **options)
    return None


# --------------------------------------------------------------------------- #
# Reranking
# --------------------------------------------------------------------------- #


class CrossEncoderReranker:
    """Rerank (query, document) pairs with a local cross-encoder model."""

    def __init__(self, model_name: str = DEFAULT_RERANKER, device: Optional[str] = None,
                 offline: Optional[bool] = None, **kwargs: Any):
        st = _sentence_transformers()
        _network_defaults()
        self.model_name = model_name
        if offline_mode(offline) and not os.path.isdir(model_name):
            os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            self.model = st.CrossEncoder(model_name, device=device or _default_device(), **kwargs)
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load reranker '{model_name}'. Pull it with "
                f"`octanedb models pull {model_name} --reranker`. Cause: {exc}"
            ) from exc

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        if not documents:
            return np.zeros(0, dtype=np.float32)
        pairs = [(query, doc or "") for doc in documents]
        return np.asarray(self.model.predict(pairs), dtype=np.float32)

    def __call__(self, query: str, documents: Sequence[str]) -> np.ndarray:
        return self.score(query, documents)


def get_reranker(spec: Any = True, **options: Any) -> Callable[[str, Sequence[str]], Any]:
    """
    Resolve a reranker: ``True`` for the default cross-encoder, a model name,
    or a callable ``fn(query, documents) -> scores``.
    """
    if callable(spec) and not isinstance(spec, str):
        return spec
    name = DEFAULT_RERANKER if spec is True else str(spec)
    key = _cache_key(name, options)
    with _CACHE_LOCK:
        reranker = _RERANKER_CACHE.get(key)
        if reranker is None:
            reranker = CrossEncoderReranker(name, **options)
            _RERANKER_CACHE[key] = reranker
        return reranker


# --------------------------------------------------------------------------- #
# Backwards-compatible helpers
# --------------------------------------------------------------------------- #


class ChromaCompatibleEmbedder(TextEmbedder):
    """Stand-alone embedder with a ChromaDB-like ``add`` method (kept for compatibility)."""

    def __init__(self, model_name: str = DEFAULT_MODEL, **kwargs: Any):
        super().__init__(model_name, **kwargs)
        self._documents: Dict[str, str] = {}
        self._next_id = 0

    def add(self, ids: Optional[Union[str, List[str]]] = None,
            documents: Union[str, List[str], None] = None,
            metadatas: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
            embeddings: Optional[Any] = None) -> Dict[str, Any]:
        if isinstance(documents, str):
            documents = [documents]
        if not documents:
            raise ValueError("No documents provided")
        n = len(documents)
        if ids is None:
            ids = [f"doc_{self._next_id + i}" for i in range(n)]
            self._next_id += n
        elif isinstance(ids, str):
            ids = [ids]
        if len(ids) != n:
            raise ValueError("Number of IDs must match number of documents")
        if metadatas is None:
            metadatas = [{} for _ in range(n)]
        elif isinstance(metadatas, dict):
            metadatas = [dict(metadatas) for _ in range(n)]
        if len(metadatas) != n:
            raise ValueError("Number of metadatas must match number of documents")
        for doc_id, text in zip(ids, documents):
            self._documents[doc_id] = text
        if embeddings is None:
            vectors = self.embed_texts(documents)
        else:
            vectors = np.asarray(embeddings, dtype=np.float32)
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
        return {"ids": ids, "embeddings": vectors, "documents": documents, "metadatas": metadatas}

    def get_document(self, doc_id: str) -> Optional[str]:
        return self._documents.get(doc_id)

    def list_documents(self) -> List[str]:
        return list(self._documents)

    def delete_document(self, doc_id: str) -> bool:
        return self._documents.pop(doc_id, None) is not None

    def clear_documents(self) -> None:
        self._documents.clear()
        self._next_id = 0

    def get_collection_info(self) -> Dict[str, Any]:
        return {"num_documents": len(self._documents), "model_info": self.get_model_info(),
                "document_ids": list(self._documents)}


def embed_texts(texts: Union[str, List[str]], model_name: str = DEFAULT_MODEL,
                **kwargs: Any) -> np.ndarray:
    """Embed texts with a shared cached model."""
    return get_embedder(model_name, **kwargs).embed_texts(texts)
