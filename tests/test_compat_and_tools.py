import json
import sys
import types

import numpy as np
import pytest

import octanedb.compat as chromadb
from octanedb import OctaneDB
from octanedb.cli import main


def test_persistent_client_round_trip(tmp_path, embed):
    with chromadb.PersistentClient(path=tmp_path / "db") as client:
        col = client.get_or_create_collection("docs", embedding_function=embed,
                                              metadata={"hnsw:space": "cosine"})
        col.add(ids=["a", "b"], documents=["red apples", "yellow bananas"],
                metadatas=[{"color": "red"}, {"color": "yellow"}])
        assert client.list_collections() == ["docs"]
    with chromadb.PersistentClient(path=tmp_path / "db") as client:
        col = client.get_collection("docs", embedding_function=embed)
        out = col.query(query_texts=["yellow bananas"], n_results=1, where={"color": "yellow"})
        assert out["ids"] == [["b"]]
        client.delete_collection("docs")
        with pytest.raises(ValueError):
            client.delete_collection("docs")


def test_backend_falls_back_when_unavailable(tmp_path, monkeypatch, rng):
    import octanedb.index as index

    with OctaneDB(storage_path=tmp_path / "db", backend="python") as db:
        db.create_collection("c", dimension=3).insert(rng.random((5, 3)))
    state_backend = "hnswlib"
    from octanedb.storage import read_snapshot, write_snapshot
    states, _ = read_snapshot(tmp_path / "db" / "octanedb.h5")
    states["c"]["config"]["backend"] = state_backend
    write_snapshot(states, tmp_path / "db" / "octanedb.h5")
    monkeypatch.setattr(index, "HNSWLIB_AVAILABLE", False)
    with OctaneDB(storage_path=tmp_path / "db") as db:
        c = db.get_collection("c")
        assert c.backend == "auto" and c.count() == 5


def test_ephemeral_client(embed):
    client = chromadb.EphemeralClient()
    col = client.create_collection("x", embedding_function=embed)
    col.upsert(ids=["1"], documents=["hello"])
    assert col.count() == 1
    assert client.count_collections() == 1
    client.reset()
    assert client.list_collections() == []


class _FakeChromaCollection:
    def __init__(self, name, n, dim, rng):
        self.name = name
        self.metadata = {"hnsw:space": "ip", "owner": "me"}
        self.ids = [f"{name}-{i}" for i in range(n)]
        self.embeddings = rng.random((n, dim)).tolist()
        self.docs = [f"doc {i}" for i in range(n)]
        self.metas = [{"i": i} if i % 2 else None for i in range(n)]

    def count(self):
        return len(self.ids)

    def get(self, include, limit, offset):
        sl = slice(offset, offset + limit)
        return {"ids": self.ids[sl], "embeddings": self.embeddings[sl],
                "documents": self.docs[sl], "metadatas": self.metas[sl]}


def test_import_from_chroma(tmp_path, monkeypatch, rng):
    sources = {"alpha": _FakeChromaCollection("alpha", 25, 4, rng),
               "beta": _FakeChromaCollection("beta", 3, 6, rng)}

    class FakeClient:
        def __init__(self, path):
            self.path = path

        def list_collections(self):
            return list(sources)

        def get_collection(self, name):
            return sources[name]

    module = types.ModuleType("chromadb")
    module.PersistentClient = FakeClient
    monkeypatch.setitem(sys.modules, "chromadb", module)

    assert main(["import-chroma", "chroma_dir", str(tmp_path / "db")]) == 0
    with OctaneDB(storage_path=tmp_path / "db", read_only=True) as db:
        alpha = db.get_collection("alpha")
        assert alpha.count() == 25 and alpha.distance_metric == "dot"
        assert alpha.metadata == {"owner": "me"}
        got = alpha.get(ids=["alpha-1"], include=["embeddings", "documents", "metadatas"])
        assert got["documents"] == ["doc 1"] and got["metadatas"] == [{"i": 1}]
        assert np.allclose(got["embeddings"][0], sources["alpha"].embeddings[1], atol=1e-6)
        assert db.get_collection("beta").dimension == 6
    assert main(["import-chroma", "chroma_dir", str(tmp_path / "db")]) == 1  # exists, no --overwrite
    assert main(["import-chroma", "chroma_dir", str(tmp_path / "db"), "--overwrite"]) == 0


def test_config_file(tmp_path, embed):
    config = tmp_path / "octanedb.toml"
    config.write_text(
        '[database]\nstorage_path = "data"\nquantization = "float16"\n\n'
        '[embedding]\nmodel = "all-MiniLM-L6-v2"\noffline = true\n\n'
        '[collections.docs]\nmetadata = { "hnsw:space" = "l2" }\n\n'
        '[collections.raw]\ndimension = 3\nembedding_model = ""\n'
    )
    db = OctaneDB.from_config(config)
    try:
        assert (tmp_path / "data").is_dir()
        docs = db.get_collection("docs")
        assert docs.distance_metric == "euclidean" and docs.quantization == "float16"
        assert docs.embedding_model == "all-MiniLM-L6-v2" and docs.dimension is None
        assert docs.embedding_options["offline"] is True
        assert db.get_collection("raw").embedding_model is None
    finally:
        db.close()
    with pytest.raises(ValueError):
        OctaneDB.from_config({"databse": {}})


def test_cli_end_to_end(tmp_path, capsys, rng):
    path = str(tmp_path / "db")
    assert main(["create", path, "--name", "v", "--dimension", "3", "--metric", "l2"]) == 0
    with OctaneDB(storage_path=path) as db:
        c = db.get_collection("v")
        c.add(ids=["a", "b", "c"], embeddings=[[0, 0, 0], [1, 1, 1], [5, 5, 5]],
              metadatas=[{"g": 1}, {"g": 2}, {"g": 2}])
        c.delete("c")
    capsys.readouterr()
    assert main(["search", path, "--collection", "v", "--vector", "[1, 1, 1]", "-k", "2",
                 "--where", "g == 2", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["id"] for r in rows] == ["b"]
    assert main(["inspect", path, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["collections"]["v"]["num_vectors"] == 2
    assert main(["verify", path, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert main(["compact", path]) == 0
    assert main(["migrate", path]) == 0
    assert main(["repair", path]) == 0
    assert main(["info"]) == 0
    assert main(["models", "list"]) == 0
    assert main(["benchmark", "--count", "300", "--dimension", "8", "--queries", "5"]) == 0
    assert main(["verify", str(tmp_path / "nothing")]) == 0  # empty is fine, just warns
    assert main(["search", path, "--collection", "missing", "--vector", "[1,1,1]"]) == 1
