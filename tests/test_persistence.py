import os
import subprocess
import sys
import textwrap
from pathlib import Path

import h5py
import msgpack
import numpy as np
import pytest

import octanedb.storage as storage
from octanedb import (
    CorruptDatabaseError,
    DatabaseLockedError,
    OctaneDB,
    repair_database,
    verify_database,
)
from octanedb.wal import read_wal

ROOT = Path(__file__).resolve().parents[1]


def run_child(code: str) -> None:
    """Run code in a fresh interpreter that exits without closing anything."""
    script = f"import sys, os\nsys.path.insert(0, {str(ROOT)!r})\n" + textwrap.dedent(code) + "\nos._exit(0)\n"
    subprocess.run([sys.executable, "-c", script], check=True, cwd=ROOT)


def make_db(path, rng, n=50):
    db = OctaneDB(storage_path=path)
    c = db.create_collection("docs", dimension=4)
    c.add(ids=[f"id{i}" for i in range(n)], embeddings=rng.random((n, 4)),
          metadatas=[{"i": i, "tags": ["x", str(i)], "nested": {"v": i}} for i in range(n)],
          documents=[f"document number {i}" for i in range(n)])
    return db, c


def test_round_trip_preserves_everything(tmp_path, rng):
    db, c = make_db(tmp_path / "db", rng)
    db.create_collection("raw", dimension=3, distance_metric="euclidean", quantization="float16")
    db.get_collection("raw").insert(rng.random((5, 3)))
    before = c.get(include=["embeddings", "metadatas", "documents"])
    db.close()

    db2 = OctaneDB(storage_path=tmp_path / "db")
    c2 = db2.get_collection("docs")
    after = c2.get(include=["embeddings", "metadatas", "documents"])
    assert after["ids"] == before["ids"]
    assert after["metadatas"] == before["metadatas"]
    assert after["documents"] == before["documents"]
    assert np.allclose(after["embeddings"], before["embeddings"], atol=1e-6)
    raw = db2.get_collection("raw")
    assert raw.distance_metric == "euclidean" and raw.quantization == "float16" and raw.count() == 5
    assert raw.insert(rng.random(3)) == 5  # auto ids continue after reload
    db2.close()


def test_index_graph_is_persisted(tmp_path, rng):
    db = OctaneDB(storage_path=tmp_path / "db", brute_force_threshold=0, backend="python", seed=1)
    c = db.create_collection("v", dimension=8)
    data = rng.random((300, 8)).astype(np.float32)
    c.insert(data)
    expected = c.search(data[7], k=5)
    db.close()
    db2 = OctaneDB(storage_path=tmp_path / "db", backend="python")
    c2 = db2.get_collection("v")
    assert c2._graph is not None and c2._graph.upto == 300  # restored, not rebuilt
    assert c2.search(data[7], k=5) == expected
    db2.close()


def test_wal_recovers_unsaved_writes_after_crash(tmp_path):
    path = tmp_path / "db"
    run_child(f"""
        from octanedb import OctaneDB
        db = OctaneDB(storage_path={str(path)!r})
        c = db.create_collection("docs", dimension=3)
        c.add(ids=["a", "b", "c"], embeddings=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
              metadatas=[{{"k": 1}}, {{"k": 2}}, {{"k": 3}}], documents=["one", "two", "three"])
        c.update(ids=["b"], metadatas=[{{"k": 20}}])
        c.delete("a")
        db.create_collection("gone", dimension=2)
        db.delete_collection("gone")
    """)
    assert not (path / "octanedb.h5").exists()  # never saved: everything lives in the WAL
    db = OctaneDB(storage_path=path)
    c = db.get_collection("docs")
    assert c.get()["ids"] == ["b", "c"]
    assert c.get(ids="b")["metadatas"] == [{"k": 20}]
    assert db.list_collections() == ["docs"]
    db.close()
    assert read_wal(path / "octanedb.wal")[0] == []  # checkpointed on close


def test_torn_wal_tail_is_discarded(tmp_path):
    path = tmp_path / "db"
    db = OctaneDB(storage_path=path, autosave=False)
    c = db.create_collection("docs", dimension=2)
    c.insert([[1.0, 0.0]], ids="a")
    c.insert([[0.0, 1.0]], ids="b")
    db._wal.close()
    db._file_lock.release()
    with open(path / "octanedb.wal", "ab") as fh:
        fh.write(b"\x10\x00\x00\x00garbage")  # simulated crash mid-append
    db2 = OctaneDB(storage_path=path)
    assert db2.get_collection("docs").get()["ids"] == ["a", "b"]
    db2.get_collection("docs").insert([[1.0, 1.0]], ids="c")  # appends after the valid prefix
    db2._wal.close()
    db2._file_lock.release()
    records, _, clean = read_wal(path / "octanedb.wal")
    assert clean and records[-1]["ids"] == ["c"]


def test_failed_save_leaves_previous_snapshot_intact(tmp_path, rng, monkeypatch):
    db, c = make_db(tmp_path / "db", rng)
    db.save()
    good = (tmp_path / "db" / "octanedb.h5").read_bytes()
    c.insert(rng.random(4), ids="new")

    def boom(path):
        raise OSError("disk full")

    monkeypatch.setattr(storage, "_fsync_file", boom)
    with pytest.raises(OSError):
        db.save()
    monkeypatch.undo()
    assert (tmp_path / "db" / "octanedb.h5").read_bytes() == good
    assert not [p for p in (tmp_path / "db").iterdir() if p.name.endswith(".tmp")]
    db.close()  # the change is still in the WAL and gets saved now
    db2 = OctaneDB(storage_path=tmp_path / "db")
    assert "new" in db2.get_collection("docs")
    db2.close()


def test_second_writer_is_locked_out(tmp_path):
    db = OctaneDB(storage_path=tmp_path / "db")
    with pytest.raises(DatabaseLockedError):
        OctaneDB(storage_path=tmp_path / "db")
    db.close()
    OctaneDB(storage_path=tmp_path / "db").close()  # released on close


def test_read_only_mode(tmp_path, rng):
    db, c = make_db(tmp_path / "db", rng)
    c.insert(rng.random(4), ids="unsaved")  # only in the WAL
    reader = OctaneDB(storage_path=tmp_path / "db", read_only=True)  # works while writer holds lock
    rc = reader.get_collection("docs")
    assert "unsaved" in rc and rc.count() == 51
    with pytest.raises(PermissionError):
        rc.insert(rng.random(4))
    with pytest.raises(PermissionError):
        reader.create_collection("x", dimension=2)
    with pytest.raises(PermissionError):
        reader.save()
    reader.close()
    db.close()
    with pytest.raises(FileNotFoundError):
        OctaneDB(storage_path=tmp_path / "missing", read_only=True)


def test_unwritable_directory_gives_clear_error(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    path = tmp_path / "ro"
    path.mkdir()
    path.chmod(0o500)
    try:
        with pytest.raises(PermissionError, match="read_only=True"):
            OctaneDB(storage_path=path)
    finally:
        path.chmod(0o700)


def test_close_is_idempotent_and_blocks_use(tmp_path, rng):
    db, c = make_db(tmp_path / "db", rng)
    db.close()
    db.close()
    with pytest.raises(RuntimeError):
        db.create_collection("x")
    with pytest.raises(RuntimeError):
        c.search(np.ones(4), k=1)


def test_context_manager_and_load(tmp_path, rng):
    with OctaneDB(storage_path=tmp_path / "db") as db:
        db.create_collection("c", dimension=2).insert([[1.0, 2.0]])
    loaded = OctaneDB.load(tmp_path / "db")
    assert len(loaded) == 1
    loaded.close()


def test_in_memory_save_to_file_and_load(tmp_path, rng):
    db = OctaneDB(dimension=4)
    db.create_collection("c").insert(rng.random((10, 4)))
    with pytest.raises(RuntimeError, match="in memory"):
        db.save()
    db.save(tmp_path / "export.h5")
    loaded = OctaneDB.load(tmp_path / "export.h5")
    assert len(loaded) == 10
    loaded.get_collection("c").insert(rng.random(4))
    loaded.close()
    again = OctaneDB.load(tmp_path / "export.h5")
    assert len(again) == 11
    again.close()


def test_delete_collection_frees_memory(tmp_path, rng):
    db, c = make_db(tmp_path / "db", rng)
    assert db.delete_collection("docs")
    assert c._store is None and c._closed
    with pytest.raises(RuntimeError):
        c.get()
    db.close()


def test_custom_embedding_function_must_be_reattached(tmp_path, embed):
    with OctaneDB(storage_path=tmp_path / "db") as db:
        db.create_collection("t", embedding_function=embed).add(ids=["a"], documents=["hello world"])
    db = OctaneDB(storage_path=tmp_path / "db")
    with pytest.raises(RuntimeError, match="custom embedding function"):
        db.get_collection("t").search_text("hello")
    c = db.get_collection("t", embedding_function=embed)
    assert c.search_text("hello", k=1)[0][0] == "a"
    db.close()


def test_change_embedding_model_survives_crash(tmp_path):
    path = tmp_path / "db"
    run_child(f"""
        import numpy as np
        from octanedb import OctaneDB
        def small(texts):
            return np.ones((len(texts), 3), dtype=np.float32)
        def big(texts):
            return np.ones((len(texts), 5), dtype=np.float32)
        db = OctaneDB(storage_path={str(path)!r})
        c = db.create_collection("t", embedding_function=small)
        c.add(ids=["a", "b"], documents=["x", "y"])
        db.save()
        c.change_embedding_model(embedding_function=big)
    """)
    db = OctaneDB(storage_path=path)
    c = db.get_collection("t")
    assert c.dimension == 5 and c.count() == 2 and c.get_document("b") == "y"
    db.close()


@pytest.mark.parametrize("failure", ["nonfinite", "oversized"])
def test_failed_reembedding_keeps_original_collection(tmp_path, embed, monkeypatch, failure):
    def other(texts):
        vectors = np.ones((len(texts), 5), dtype=np.float32)
        if failure == "nonfinite" and "second" in texts:
            vectors[texts.index("second"), 0] = np.nan
        return vectors

    path = tmp_path / "db"
    with OctaneDB(storage_path=path) as db:
        c = db.create_collection("docs", embedding_function=embed)
        c.add(ids=["a", "b"], documents=["first", "second"], metadatas=[{"i": 1}, {"i": 2}])
        db.save()
        config, rows, embedder = c.config(), c.get(), c.embedder
        vectors = c.peek()["embeddings"]
        if failure == "oversized":
            monkeypatch.setattr("octanedb.wal.MAX_RECORD_BYTES", 1)
        with pytest.raises(ValueError, match="NaN" if failure == "nonfinite" else "too large"):
            c.change_embedding_model(embedding_function=other, offline=True)
        assert c.config() == config and c.embedder is embedder
        assert c.get() == rows
        np.testing.assert_array_equal(c.peek()["embeddings"], vectors)
        assert read_wal(path / "octanedb.wal")[0] == []
    with OctaneDB(storage_path=path) as db:
        c = db.get_collection("docs")
        assert c.config() == config and c.get() == rows
        np.testing.assert_array_equal(c.peek()["embeddings"], vectors)


def test_torn_reembedding_preserves_snapshot_and_prior_writes(tmp_path, embed):
    path = tmp_path / "db"
    with OctaneDB(storage_path=path, autosave=False) as db:
        c = db.create_collection("docs", dimension=2)
        c.add(ids=["a"], documents=["first"], embeddings=[[1, 0]])
        db.save()
        c.add(ids=["b"], documents=["second"], embeddings=[[0, 1]])
        c.change_embedding_model(embedding_function=embed)
    wal = path / "octanedb.wal"
    with wal.open("r+b") as fh:
        fh.truncate(wal.stat().st_size - 1)
    assert not read_wal(wal)[2]
    with OctaneDB(storage_path=path) as db:
        c = db.get_collection("docs")
        assert c.dimension == 2 and c.get()["documents"] == ["first", "second"]
        np.testing.assert_array_equal(c.peek()["embeddings"], np.eye(2))


@pytest.mark.parametrize("failure", ["partial", "sync"])
def test_writes_after_failed_reembedding_replay(tmp_path, embed, monkeypatch, failure):
    path = tmp_path / "db"
    with OctaneDB(storage_path=path, autosave=False) as db:
        c = db.create_collection("docs", dimension=2)
        c.add(ids=["a"], documents=["first"], embeddings=[[1, 0]])
        wal = db._wal
        write = wal._fh.write

        def fail_write(data):
            if len(data) <= 8:  # allow the header through
                return write(data)
            write(data[:len(data) // 2])
            raise OSError("partial write")

        def fail_sync():
            wal._fh.flush()
            raise OSError("sync failed")

        with monkeypatch.context() as patch:
            if failure == "partial":
                patch.setattr(wal._fh, "write", fail_write)
            else:
                patch.setattr(wal, "_sync", fail_sync)
            with pytest.raises(OSError, match="partial write|sync failed"):
                c.change_embedding_model(embedding_function=embed)
        c.add(ids=["b"], documents=["second"], embeddings=[[0, 1]])
    with OctaneDB(storage_path=path) as db:
        c = db.get_collection("docs")
        assert c.dimension == 2 and c.get()["documents"] == ["first", "second"]


@pytest.mark.parametrize("operation", ["reembed", "drop"])
def test_failed_wal_rollback_closes_without_checkpoint(tmp_path, embed, monkeypatch, operation):
    path = tmp_path / "db"
    with OctaneDB(storage_path=path) as db:
        c = db.create_collection("docs", dimension=2)
        c.add(ids=["a"], documents=["first"], embeddings=[[1, 0]])
        db.save()
        c.add(ids=["b"], documents=["second"], embeddings=[[0, 1]])
        wal = db._wal
        write = wal._fh.write

        def short_write(data):
            return write(data if len(data) <= 8 else data[:len(data) // 2])

        def fail_rollback(path, offset):
            raise OSError("truncate failed")

        monkeypatch.setattr(wal._fh, "write", short_write)
        monkeypatch.setattr(wal, "truncate_to", fail_rollback)
        with pytest.raises(OSError, match="truncate failed"):
            if operation == "drop":
                db.delete_collection("docs")
            else:
                c.change_embedding_model(embedding_function=embed)
        assert db.closed
        with pytest.raises(RuntimeError, match="closed"):
            c.add(ids=["c"], embeddings=[[1, 1]])
        with pytest.raises(RuntimeError, match="closed"):
            c.delete("a")
        with pytest.raises(RuntimeError, match="closed"):
            c.clear()
        with pytest.raises(RuntimeError, match="closed"):
            db.save()
    assert not read_wal(path / "octanedb.wal")[2]
    with OctaneDB(storage_path=path) as db:
        c = db.get_collection("docs")
        assert c.dimension == 2 and c.get()["documents"] == ["first", "second"]
        np.testing.assert_array_equal(c.peek()["embeddings"], np.eye(2))


def test_reembedding_keeps_original_text_when_embedder_mutates_input(tmp_path):
    class Lowercase:
        dimension = 3

        def embed_texts(self, texts):
            texts[:] = [text.lower() for text in texts]
            return np.ones((len(texts), self.dimension))

    path = tmp_path / "db"
    with OctaneDB(storage_path=path, autosave=False) as db:
        c = db.create_collection("docs", dimension=2)
        c.add(ids=["a"], documents=["Original"], embeddings=[[1, 0]])
        c.change_embedding_model(embedding_function=Lowercase())
        assert c.get_document("a") == "Original"
    with OctaneDB(storage_path=path) as db:
        assert db.get_collection("docs").get_document("a") == "Original"


@pytest.mark.parametrize("stale_wal", [False, True])
def test_reembedding_checkpoint(tmp_path, embed, monkeypatch, stale_wal):
    path = tmp_path / "db"
    with OctaneDB(storage_path=path) as db:
        c = db.create_collection("docs", dimension=2, quantization="int8")
        c.add(ids=["a"], documents=["first"], embeddings=[[1, 0]])
        db.save()
        c.add(ids=["b"], documents=["second"], embeddings=[[0, 1]])
        if stale_wal:
            # The snapshot was installed, but the process died before WAL reset.
            monkeypatch.setattr(db._wal, "reset", lambda: None)
        db.wal_checkpoint_bytes = 1
        c.change_embedding_model(embedding_function=embed)
        assert c is db.get_collection("docs")
        assert bool(read_wal(path / "octanedb.wal")[0]) == stale_wal
    with OctaneDB(storage_path=path) as db:
        c = db.get_collection("docs")
        assert c.embedding_function_name == embed.__name__ and c.quantization == "int8"
        assert c.get()["ids"] == ["a", "b"]
        np.testing.assert_allclose(c.peek()["embeddings"], embed(["first", "second"]))


def write_v1_file(path, rng):
    vectors = rng.random((4, 3)).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset("db_info", data=np.frombuffer(msgpack.packb({"version": "0.1.0"}), dtype=np.uint8))
        f.create_dataset("collection_metadata", data=np.frombuffer(
            msgpack.packb({"old": {"m": 8, "ef_search": 50}}), dtype=np.uint8))
        g = f.create_group("old")
        g.attrs["dimension"] = 3
        g.attrs["index_type"] = "hnsw"
        g.attrs["distance_metric"] = "cosine"
        g.create_dataset("vectors", data=vectors)
        g.create_dataset("vector_ids", data=np.arange(4))
        meta = {str(i): {"n": i} for i in range(4)}
        g.create_dataset("metadata", data=np.frombuffer(msgpack.packb(meta), dtype=np.uint8))
    return vectors


def test_legacy_v1_files_load_and_migrate(tmp_path, rng):
    path = tmp_path / "legacy.h5"
    vectors = write_v1_file(path, rng)
    db = OctaneDB.load(path)
    c = db.get_collection("old")
    assert c.count() == 4 and c.m == 8 and c.get(ids=2)["metadatas"] == [{"n": 2}]
    assert c.search(vectors[2], k=1)[0][0] == 2
    db.close()  # upgrades on close
    with h5py.File(path, "r") as f:
        assert f.attrs["format_version"] == storage.FORMAT_VERSION


def test_verify_detects_corruption_and_repair_recovers(tmp_path, rng):
    path = tmp_path / "db"
    db, _ = make_db(path, rng)
    db.create_collection("second", dimension=2).insert([[1.0, 0.0]])
    db.close()
    assert verify_database(path)["ok"]

    snapshot = path / "octanedb.h5"
    with h5py.File(snapshot, "r") as f:
        offset = f["collections/docs/store/codes"].id.get_chunk_info(0).byte_offset
    data = bytearray(snapshot.read_bytes())
    data[offset + 10] ^= 0xFF  # flip bits inside the vector data
    snapshot.write_bytes(bytes(data))

    report = verify_database(path)
    assert not report["ok"] and any("docs" in e for e in report["errors"])
    with pytest.raises(CorruptDatabaseError, match="repair"):
        OctaneDB(storage_path=path)

    result = repair_database(path)
    assert "second" in result["recovered"] and any("docs" in d for d in result["dropped"])
    assert Path(result["backup"]).exists()
    db = OctaneDB(storage_path=path)
    assert db.list_collections() == ["second"]
    db.close()
    assert verify_database(path)["ok"]


def test_wal_checkpoint_when_large(tmp_path, rng):
    db = OctaneDB(storage_path=tmp_path / "db", wal_checkpoint_bytes=2000, fsync=False)
    c = db.create_collection("c", dimension=16)
    for i in range(20):
        c.insert(rng.random((5, 16)))
    assert (tmp_path / "db" / "octanedb.h5").exists()
    assert db._wal.size < 4000
    db.close()


def test_file_mode_paths(tmp_path, rng):
    path = tmp_path / "single.h5"
    with OctaneDB(storage_path=path) as db:
        db.create_collection("c", dimension=2).insert([[1.0, 0.0]])
    assert path.exists() and (tmp_path / "single.h5.wal").exists()
