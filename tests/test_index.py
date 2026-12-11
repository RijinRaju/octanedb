import numpy as np
import pytest

from octanedb.index import (
    HNSWLIB_AVAILABLE,
    FlatIndex,
    HNSWIndex,
    PythonHNSWGraph,
    VectorStore,
    exact_knn,
    normalize_metric,
)

BACKENDS = ["python"] + (["hnswlib"] if HNSWLIB_AVAILABLE else [])


def recall(approx, exact):
    hits = [len({a for a, _ in r} & {e for e, _ in t}) / len(t) for r, t in zip(approx, exact)]
    return float(np.mean(hits))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("metric", ["cosine", "euclidean", "dot"])
def test_hnsw_recall(backend, metric, rng):
    data = rng.standard_normal((1500, 24)).astype(np.float32)
    queries = rng.standard_normal((30, 24)).astype(np.float32)
    hnsw = HNSWIndex(24, distance_metric=metric, backend=backend, seed=7, ef_construction=100)
    flat = FlatIndex(24, distance_metric=metric)
    hnsw.build(data)
    flat.build(data)
    approx = [hnsw.search(q, 10) for q in queries]
    exact = [flat.search(q, 10) for q in queries]
    assert recall(approx, exact) >= 0.9


def test_python_hnsw_manhattan_and_chebyshev(rng):
    data = rng.random((600, 8)).astype(np.float32)
    for metric in ("manhattan", "chebyshev"):
        hnsw = HNSWIndex(8, distance_metric=metric, backend="python", seed=3)
        flat = FlatIndex(8, distance_metric=metric)
        hnsw.build(data)
        flat.build(data)
        q = data[:20] + 0.01
        assert recall([hnsw.search(x, 5) for x in q], [flat.search(x, 5) for x in q]) >= 0.9


def test_incremental_add_does_not_rebuild(rng):
    data = rng.standard_normal((400, 16)).astype(np.float32)
    hnsw = HNSWIndex(16, backend="python", seed=1)
    hnsw.add(data[:300])
    graph = hnsw._graph
    hnsw.add(data[300:])
    assert hnsw._graph is graph  # same graph object, only new nodes linked
    assert graph.upto == 400
    assert hnsw.search(data[350], 1)[0][0] == 350


@pytest.mark.parametrize("backend", BACKENDS)
def test_deleted_vectors_are_never_returned(backend, rng):
    data = rng.standard_normal((300, 8)).astype(np.float32)
    hnsw = HNSWIndex(8, backend=backend, seed=2)
    hnsw.build(data)
    hnsw.delete(5)
    assert all(i != 5 for i, _ in hnsw.search(data[5], 10))
    assert len(hnsw) == 299


def test_distances_match_definitions(rng):
    a = rng.standard_normal(6).astype(np.float32)
    b = rng.standard_normal(6).astype(np.float32)
    expected = {
        "cosine": 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)),
        "euclidean": np.linalg.norm(a - b),
        "dot": -(a @ b),
        "manhattan": np.abs(a - b).sum(),
        "chebyshev": np.abs(a - b).max(),
    }
    for metric, value in expected.items():
        flat = FlatIndex(6, distance_metric=metric)
        flat.build(b.reshape(1, -1))
        assert flat.search(a, 1)[0][1] == pytest.approx(value, rel=1e-5, abs=1e-5)


def test_metric_aliases():
    assert normalize_metric("l2") == "euclidean"
    assert normalize_metric("IP") == "dot"
    with pytest.raises(ValueError):
        normalize_metric("hamming")


@pytest.mark.parametrize("quantization,tol", [(None, 1e-6), ("float16", 1e-2), ("int8", 5e-2)])
def test_quantization_round_trip_and_memory(quantization, tol, rng):
    data = rng.standard_normal((200, 32)).astype(np.float32)
    store = VectorStore(32, "cosine", quantization)
    store.append(data)
    restored = store.original(np.arange(200))
    assert np.max(np.abs(restored - data)) / np.max(np.abs(data)) < tol
    full = VectorStore(32, "cosine")
    full.append(data)
    if quantization:
        assert store.nbytes < full.nbytes


def test_int8_quantized_search_keeps_recall(rng):
    data = rng.standard_normal((2000, 32)).astype(np.float32)
    queries = rng.standard_normal((30, 32)).astype(np.float32)
    exact_store = VectorStore(32, "cosine")
    exact_store.append(data)
    q8 = VectorStore(32, "cosine", "int8")
    q8.append(data)
    approx = [exact_knn(q8, q8.prepare_query(q), 10) for q in queries]
    exact = [exact_knn(exact_store, exact_store.prepare_query(q), 10) for q in queries]
    assert recall(approx, exact) >= 0.9


def test_store_rejects_bad_vectors():
    store = VectorStore(3)
    with pytest.raises(ValueError):
        store.append([[1.0, 2.0]])
    with pytest.raises(ValueError):
        store.append([[1.0, np.nan, 2.0]])
    with pytest.raises(ValueError):
        store.prepare_query([1.0, 2.0])


def test_zero_vector_cosine_is_safe():
    store = VectorStore(3)
    store.append([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    found = exact_knn(store, store.prepare_query([1.0, 0.0, 0.0]), 2)
    assert found[0][0] == 1
    assert np.isfinite(found[1][1])


def test_python_graph_state_round_trip(rng):
    data = rng.standard_normal((300, 8)).astype(np.float32)
    store = VectorStore(8)
    store.append(data)
    graph = PythonHNSWGraph(store, m=8, ef_construction=64, seed=1)
    graph.add_until(store.size)
    restored = PythonHNSWGraph.from_state(store, graph.state(), m=8, ef_construction=64)
    q = store.prepare_query(data[10])
    assert restored.knn(q, 5, 50) == graph.knn(q, 5, 50)


def test_python_graph_state_rejects_corruption(rng):
    store = VectorStore(4)
    store.append(rng.standard_normal((50, 4)))
    graph = PythonHNSWGraph(store, m=4, ef_construction=16, seed=1)
    graph.add_until(store.size)
    state = graph.state()
    state["l0_data"] = state["l0_data"].copy()
    state["l0_data"][0] = 10_000
    with pytest.raises(ValueError):
        PythonHNSWGraph.from_state(store, state, m=4, ef_construction=16)


def test_filtered_graph_search_only_returns_eligible(rng):
    data = rng.standard_normal((500, 8)).astype(np.float32)
    store = VectorStore(8)
    store.append(data)
    graph = PythonHNSWGraph(store, m=8, ef_construction=64, seed=1)
    graph.add_until(store.size)
    eligible = np.zeros(500, dtype=bool)
    eligible[::7] = True
    found = graph.knn(store.prepare_query(data[3]), 10, 64, eligible)
    assert found and all(eligible[label] for label, _ in found)
