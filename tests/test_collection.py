import numpy as np
import pytest

from octanedb import Collection, EmbeddingMismatchError, OctaneDB
from octanedb.filters import FilterError


@pytest.fixture
def vec_db(rng):
    db = OctaneDB(dimension=8)
    db.create_collection("items")
    vectors = rng.random((60, 8)).astype(np.float32)
    db.insert(vectors, metadata=[{"group": "a" if i % 10 == 0 else "b", "n": i} for i in range(60)])
    return db, vectors


@pytest.fixture
def docs(embed, fruits):
    collection = Collection("fruits", embedding_function=embed)
    collection.add(ids=[f[0] for f in fruits], documents=[f[1] for f in fruits],
                   metadatas=[f[2] for f in fruits])
    return collection


def test_filter_is_applied(vec_db):
    db, vectors = vec_db
    results = db.search(vectors[1], k=5, filter={"group": "a"}, include_metadata=True)
    assert len(results) == 5
    assert all(meta["group"] == "a" for _, _, meta in results)
    assert [r[0] for r in db.search(vectors[1], k=3, filter="group == 'a' and n >= 30")] \
        and all(r[0] >= 30 for r in db.search(vectors[1], k=3, filter="group == 'a' and n >= 30"))


def test_filtered_search_returns_k_even_when_selective_on_graph(rng):
    collection = Collection("big", dimension=8, brute_force_threshold=50, backend="python", seed=1)
    vectors = rng.random((800, 8)).astype(np.float32)
    collection.insert(vectors, metadata=[{"rare": i % 97 == 0} for i in range(800)])
    results = collection.search(vectors[0], k=5, filter={"rare": True})
    assert len(results) == 5
    assert all(doc_id % 97 == 0 for doc_id, _, _ in results)


def test_invalid_filter_raises_instead_of_ignoring(vec_db):
    db, vectors = vec_db
    with pytest.raises(FilterError):
        db.search(vectors[0], k=3, filter={"group": {"$equals": "a"}})


def test_insert_is_incremental_and_ids_are_stable(rng):
    collection = Collection("c", dimension=8, brute_force_threshold=0, backend="python", seed=1)
    first = collection.insert(rng.random((200, 8)))
    assert first == list(range(200))
    collection.search(rng.random(8), k=3)
    graph = collection._graph
    new_id = collection.insert(rng.random(8))
    assert new_id == 200
    collection.search(rng.random(8), k=3)
    assert collection._graph is graph and graph.upto == 201


def test_legacy_update_delete_get_vector(vec_db, rng):
    db, vectors = vec_db
    new = rng.random(8).astype(np.float32)
    db.update(3, new, {"group": "z"})
    vec, meta = db.get_vector(3, include_metadata=True)
    assert np.allclose(vec, new, atol=1e-6) and meta == {"group": "z"}
    db.update(3, new)  # metadata kept when not given
    assert db.get_vector(3, include_metadata=True)[1] == {"group": "z"}
    db.delete(3)
    assert 3 not in db._current()
    with pytest.raises(ValueError):
        db.delete(3)
    with pytest.raises(ValueError):
        db.get_vector(3)
    db.delete_batch([4, 5])
    assert db._current().count() == 57
    with pytest.raises(ValueError):
        db.delete_batch([6, 999])
    assert 6 in db._current()  # nothing deleted when one id is missing


def test_duplicate_ids_rejected(rng):
    collection = Collection("c", dimension=4)
    collection.insert(rng.random(4), ids="x")
    with pytest.raises(ValueError, match="already exists"):
        collection.insert(rng.random(4), ids="x")
    with pytest.raises(ValueError, match="Duplicate"):
        collection.add(ids=["y", "y"], embeddings=rng.random((2, 4)))


def test_dimension_and_value_validation(rng):
    collection = Collection("c", dimension=4)
    with pytest.raises(ValueError):
        collection.insert(rng.random(5))
    with pytest.raises(ValueError):
        collection.insert([[np.inf, 0, 0, 0]])
    with pytest.raises(TypeError):
        collection.insert(rng.random(4), metadata={"bad": object()})
    with pytest.raises(TypeError):
        collection.insert(rng.random(4), ids=1.5)


def test_metadata_numpy_values_are_cleaned(rng):
    collection = Collection("c", dimension=4)
    collection.insert(rng.random(4), metadata={"n": np.int64(3), "v": np.array([1, 2]), "t": (1, 2)},
                      ids="a")
    assert collection.get(ids="a")["metadatas"][0] == {"n": 3, "v": [1, 2], "t": [1, 2]}


def test_dimension_inferred_from_first_insert(rng):
    collection = Collection("c")
    collection.insert(rng.random((3, 5)))
    assert collection.dimension == 5


def test_chroma_style_crud(docs, embed):
    assert docs.count() == 5
    got = docs.get(ids=["mango", "nope"], include=["documents", "metadatas", "embeddings"])
    assert got["ids"] == ["mango"] and got["documents"][0].startswith("Mango")
    assert got["embeddings"].shape == (1, 256)
    assert docs.get(where={"category": "citrus"})["ids"] == ["orange", "lemon"]
    assert docs.get(where_document={"$contains": "sweet"})["ids"] == ["apple", "mango"]
    assert docs.get(limit=2, offset=1)["ids"] == ["banana", "mango"]
    assert len(docs.peek(3)["ids"]) == 3

    docs.update(ids=["banana"], metadatas=[{"category": "tropical", "price": 9}])
    assert docs.get(ids="banana")["metadatas"][0]["price"] == 9
    docs.update(ids=["banana"], documents=["Banana bread is sweet"])
    assert docs.get_document("banana") == "Banana bread is sweet"
    assert np.allclose(docs.get_vector("banana"), embed(["Banana bread is sweet"])[0], atol=1e-6)
    with pytest.raises(ValueError):
        docs.update(ids=["kiwi"], metadatas=[{}])

    docs.upsert(ids=["kiwi", "apple"], documents=["Kiwi is green", "Apple pie"],
                metadatas=[{"category": "exotic"}, {"category": "temperate"}])
    assert docs.count() == 6 and docs.get_document("apple") == "Apple pie"

    assert docs.delete(where={"category": "citrus"}) == 2
    assert docs.delete(ids=["missing"]) == 0
    assert docs.delete(ids=["kiwi", "apple"], where={"category": "exotic"}) == 1
    assert sorted(docs.get()["ids"]) == ["apple", "banana", "mango"]
    with pytest.raises(ValueError):
        docs.delete()


def test_query_returns_chroma_shape(docs):
    out = docs.query(query_texts=["sweet tropical fruit", "citrus"], n_results=2,
                     where={"price": {"$gte": 1}})
    assert len(out["ids"]) == 2 and len(out["ids"][0]) == 2
    assert out["ids"][0][0] == "mango"
    assert out["distances"][0][0] <= out["distances"][0][1]
    assert out["embeddings"] is None and out["metadatas"][0][0]["category"] == "tropical"


def test_search_text_modes(docs):
    vector = docs.search_text("sweet tropical fruit", k=2)
    assert vector[0][0] == "mango"
    keyword = docs.search_text("potassium", k=3, mode="keyword")
    assert [r[0] for r in keyword] == ["banana"]
    hybrid = docs.search_text("sour citrus drinks", k=3, mode="hybrid", include_metadata=True)
    assert hybrid[0][0] == "lemon" and hybrid[0][2]["category"] == "citrus"
    filtered = docs.search_text("fruit", k=5, mode="keyword", filter={"category": "tropical"})
    assert {r[0] for r in filtered} == {"banana", "mango"}
    with pytest.raises(ValueError):
        docs.search_text("x", mode="magic")


def test_bm25_index_tracks_updates_and_deletes(docs):
    assert docs.search_text("potassium", mode="keyword")[0][0] == "banana"
    docs.update(ids=["banana"], documents=["Banana smoothie"])
    assert docs.search_text("potassium", mode="keyword") == []
    docs.delete("mango")
    assert all(r[0] != "mango" for r in docs.search_text("seed", mode="keyword"))


def test_rerank_with_callable(docs):
    def reranker(query, documents):
        return [1.0 if "Lemon" in d else 0.0 for d in documents]

    results = docs.search_text("fruit", k=2, rerank=reranker)
    assert results[0][0] == "lemon" and results[0][1] == 1.0


def test_embedding_mismatch_is_refused(docs):
    with pytest.raises(EmbeddingMismatchError):
        docs.set_embedding_function(lambda texts: np.ones((len(texts), 10)))
        docs.add(ids=["x"], documents=["something"])


def test_change_embedding_model_reembeds(docs):
    def other(texts):
        return np.random.default_rng(0).random((len(texts), 12)).astype(np.float32)

    docs.change_embedding_model(embedding_function=other)
    assert docs.dimension == 12 and docs.count() == 5
    assert docs.get_document("lemon").startswith("Lemon")
    assert len(docs.search_text("anything", k=3)) == 3


def test_change_embedding_model_refuses_records_without_text(rng, embed):
    collection = Collection("c", embedding_function=embed)
    collection.add(ids=["a"], documents=["hello"])
    collection.add(ids=["b"], embeddings=rng.random((1, 256)))
    with pytest.raises(ValueError, match="without document text"):
        collection.change_embedding_model(embedding_function=embed)


def test_compaction_reclaims_space(rng):
    collection = Collection("c", dimension=4, auto_compact_ratio=0.9)
    collection.insert(rng.random((100, 4)), ids=[f"id{i}" for i in range(100)])
    collection.delete(ids=[f"id{i}" for i in range(0, 100, 2)])
    assert collection._store.size == 100
    assert collection.compact() == 50
    assert collection._store.size == 50 and collection.count() == 50
    assert collection.get(ids="id1")["ids"] == ["id1"]
    assert collection.search(collection.get_vector("id51"), k=1)[0][0] == "id51"


def test_auto_compaction(rng):
    collection = Collection("c", dimension=4, auto_compact_ratio=0.5)
    collection.insert(rng.random((1200, 4)))
    collection.delete(ids=list(range(700)))
    assert collection._store.size == 500


def test_add_heuristic_accepts_vectors_positionally(rng):
    collection = Collection("c", dimension=3)
    result = collection.add(["a"], [[0.1, 0.2, 0.3]])
    assert result["ids"] == ["a"] and collection.count() == 1


def test_collection_metadata_hnsw_space():
    collection = Collection("c", dimension=3, metadata={"hnsw:space": "l2"})
    assert collection.distance_metric == "euclidean"


def test_invalid_collection_name():
    with pytest.raises(ValueError):
        Collection("bad/name", dimension=3)


def test_text_without_model_has_clear_error(rng):
    collection = Collection("c", dimension=3)
    with pytest.raises(RuntimeError, match="no embedding model"):
        collection.search_text("hello")


def test_legacy_readme_flow(embed):
    db = OctaneDB(dimension=256, embedding_function=embed)
    db.create_collection("documents")
    db.use_collection("documents")
    db.add(ids=["doc1", "doc2"], documents=["This is a document about pineapple",
                                            "This is a document about oranges"],
           metadatas=[{"category": "tropical"}, {"category": "citrus"}])
    results = db.search_text(query_text="pineapple", k=2, filter="category == 'tropical'",
                             include_metadata=True)
    assert [r[0] for r in results] == ["doc1"]
    assert db.get_document("doc1").endswith("pineapple")
    assert db.list_documents() == ["doc1", "doc2"]
    assert db.delete_document("doc2") and not db.delete_document("doc2")
    batch = db.search_text_batch(["pineapple", "oranges"], k=1)
    assert batch[0][0][0] == "doc1"
    stats = db.get_stats()
    assert stats["total_vectors"] == 1 and stats["collection_count"] == 1


def test_search_batch(vec_db):
    db, vectors = vec_db
    out = db.search_batch(vectors[:3], k=2)
    assert [r[0][0] for r in out] == [0, 1, 2]


def test_unknown_options_raise():
    with pytest.raises(TypeError):
        OctaneDB(dimension=3, not_an_option=1)
    db = OctaneDB(dimension=3)
    with pytest.raises(TypeError):
        db.create_collection("x", colour="red")
    with pytest.raises(ValueError):
        OctaneDB(dimension=3, storage_mode="persistent")
