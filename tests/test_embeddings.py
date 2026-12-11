import sys
import types

import numpy as np
import pytest

from octanedb import Collection, EmbeddingError, OctaneDB
from octanedb import embeddings as emb


class FakeSentenceTransformer:
    loads = []

    def __init__(self, name, device=None, local_files_only=False, backend=None, **kwargs):
        FakeSentenceTransformer.loads.append({"name": name, "local_files_only": local_files_only,
                                             "backend": backend, "device": device})
        if local_files_only and name == "not-cached":
            raise OSError("not found in cache")
        self.dim = 768 if "mpnet" in name else 8

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True,
               convert_to_numpy=True):
        out = np.array([[len(t) + i for i in range(self.dim)] for t in texts], dtype=np.float32)
        if normalize_embeddings:
            out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out


class FakeCrossEncoder:
    def __init__(self, name, device=None, **kwargs):
        self.name = name

    def predict(self, pairs):
        return [float(len(doc)) for _, doc in pairs]


@pytest.fixture
def fake_st(monkeypatch):
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    module.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    FakeSentenceTransformer.loads = []
    emb.clear_model_cache()
    return module


def test_model_is_loaded_lazily_and_shared(fake_st):
    db = OctaneDB(embedding_model="my-model", device="cpu")
    a = db.create_collection("a")
    b = db.create_collection("b")
    assert FakeSentenceTransformer.loads == []  # nothing loaded at create time
    a.add(ids=["x"], documents=["hello"])
    b.add(ids=["y"], documents=["world"])
    assert len(FakeSentenceTransformer.loads) == 1  # one shared model
    assert a.dimension == 8 and b.dimension == 8


def test_known_model_dimension_without_loading(fake_st):
    collection = Collection("c", dimension=384, embedding_model="all-mpnet-base-v2")
    assert collection.dimension == 768  # model's dimension wins over a mismatched setting
    assert FakeSentenceTransformer.loads == []


def test_raw_embeddings_of_any_size_with_default_model(fake_st):
    collection = Collection("c", embedding_model="all-MiniLM-L6-v2")
    collection.add(ids=["a"], embeddings=[[0.1] * 1536])
    assert collection.dimension == 1536
    assert FakeSentenceTransformer.loads == []


def test_offline_mode_uses_local_files_only(fake_st, monkeypatch):
    monkeypatch.setenv("OCTANEDB_OFFLINE", "1")
    emb.get_embedder("cached-model").embed_texts(["x"])
    assert FakeSentenceTransformer.loads[-1]["local_files_only"] is True
    with pytest.raises(EmbeddingError, match="models pull not-cached"):
        emb.TextEmbedder("not-cached")


def test_backend_option_is_passed_through(fake_st):
    collection = Collection("c", embedding_model="m", embedding_options={"backend": "onnx"})
    collection.add(ids=["a"], documents=["text"])
    assert FakeSentenceTransformer.loads[-1]["backend"] == "onnx"


def test_download_timeouts_are_set(fake_st, monkeypatch):
    monkeypatch.delenv("HF_HUB_DOWNLOAD_TIMEOUT", raising=False)
    emb.TextEmbedder("m")
    import os

    assert os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] == "30"


def test_model_mismatch_on_reopen_is_detected(fake_st, tmp_path):
    with OctaneDB(storage_path=tmp_path / "db", embedding_model="small-model") as db:
        db.create_collection("c").add(ids=["a"], documents=["hello"])
    db = OctaneDB(storage_path=tmp_path / "db")
    c = db.get_collection("c")
    assert c.embedding_model == "small-model"  # model choice persisted with the collection
    c.embedding_model = "big-mpnet"
    c._embedder = None
    with pytest.raises(ValueError, match="re-embed"):
        c.add(ids=["b"], documents=["mismatch"])
    db.close()


def test_default_reranker(fake_st):
    collection = Collection("c", embedding_model="m")
    collection.add(ids=["short", "longer"], documents=["ab", "abcdefgh"])
    results = collection.search_text("q", k=2, rerank=True)
    assert [r[0] for r in results] == ["longer", "short"]


def test_function_embedder_infers_dimension_and_batches():
    calls = []

    def fn(texts):
        calls.append(len(texts))
        return np.ones((len(texts), 3))

    embedder = emb.FunctionEmbedder(fn)
    assert embedder.embed_texts(["a"] * 70, batch_size=32).shape == (70, 3)
    assert calls == [32, 32, 6]
    assert embedder.dimension == 3


def test_function_embedder_validates_output():
    embedder = emb.FunctionEmbedder(lambda texts: np.ones((1, 3)))
    with pytest.raises(EmbeddingError):
        embedder.embed_texts(["a", "b"])


def test_pull_model(fake_st):
    assert emb.pull_model("m")["dimension"] == 8
    assert emb.pull_model("r", reranker=True)["kind"] == "reranker"


def test_missing_sentence_transformers_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="pip install sentence-transformers"):
        emb.TextEmbedder("m")
