<img width="3780" height="1890" alt="CTANE (1)" src="https://github.com/user-attachments/assets/a9a11642-685d-4545-9cc7-8d6468ff6fed" />

# OctaneDB - Lightweight, Fully Local Vector Database

[![PyPI version](https://badge.fury.io/py/octanedb.svg)](https://badge.fury.io/py/octanedb)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**OctaneDB** is a vector database that runs entirely inside your Python process: built-in
embedding models, HNSW search, metadata filters, keyword and hybrid search, and crash-safe
persistence. There is no server and no network calls once your models are downloaded.

## Why OctaneDB

OctaneDB is designed around problems users commonly report with local vector databases:

| Common pain point | What OctaneDB does |
|---|---|
| Data silently kept only in memory | `storage_path=` makes a database persistent, existing data is loaded automatically, and asking for persistence without a path raises an error |
| Lost or corrupted data after a crash | Every write goes to a checksummed **write-ahead log** before it returns. Snapshots are written atomically (temp file, fsync, rename) with per-dataset checksums |
| No way to close a client; files stay locked | `db.close()` and `with OctaneDB(...) as db:` checkpoint, release the lock and free memory |
| Two processes corrupting one database | An exclusive **file lock** for writers; `read_only=True` for any number of readers |
| Filters silently ignored, or fewer than `k` results | Filters are applied **during** the search, so you always get `k` matches when they exist. Typos in filters raise errors |
| Index rebuilt on every insert | **Incremental HNSW**: new vectors are linked into the existing graph, and the graph is saved with the data |
| Model download hangs or fails offline | Models load **lazily**, `offline=True` never touches the network, and `octanedb models pull` pre-downloads them |
| Mixed embeddings from different models | The model is stored per collection; mismatches raise, and `change_embedding_model()` re-embeds everything |
| No keyword or hybrid search | Built-in **BM25** and **hybrid** (rank fusion) search, plus optional local **cross-encoder reranking** |
| Storage bloat | Deletes are reclaimed by automatic or manual **compaction**; `float16`/`int8` **quantization** cuts vector memory by 2-4x |
| Painful upgrades | Versioned file format; older files are read and upgraded automatically (`octanedb migrate`) |
| Hard to switch | A **ChromaDB-compatible** API (`octanedb.compat`) and `octanedb import-chroma` |

## Installation

```bash
pip install octanedb                 # core + sentence-transformers embeddings
pip install "octanedb[fast]"         # + hnswlib: ~50-100x faster index builds (needs a C++ compiler)
pip install "octanedb[onnx]"         # + run embedding models with ONNX Runtime
pip install "octanedb[chroma]"       # + import data from ChromaDB
```

Without `hnswlib`, OctaneDB uses its own pure-Python HNSW implementation automatically.

## Quick start

```python
from octanedb import OctaneDB

# Persistent database with a built-in embedding model
with OctaneDB(storage_path="./my_db", embedding_model="all-MiniLM-L6-v2") as db:
    docs = db.get_or_create_collection("fruits")
    docs.add(
        ids=["apple", "banana", "mango"],
        documents=[
            "Apple is a sweet and crunchy fruit that grows on trees",
            "Banana is a yellow tropical fruit rich in potassium",
            "Mango is a sweet tropical fruit with a large seed",
        ],
        metadatas=[
            {"category": "temperate", "price": 3},
            {"category": "tropical", "price": 1},
            {"category": "tropical", "price": 5},
        ],
    )

    for doc_id, distance, metadata in docs.search_text(
        "sweet fruit", k=2, filter="category == 'tropical'", include_metadata=True
    ):
        print(doc_id, round(distance, 3), metadata, docs.get_document(doc_id))
# Closing checkpoints the data and releases the lock. Reopen with the same storage_path.
```

In-memory use is the same without `storage_path`. You can still export with `db.save("backup.h5")`.

### Raw vectors

```python
import numpy as np
from octanedb import OctaneDB

db = OctaneDB(dimension=128)
vectors = db.create_collection("vectors")
ids = vectors.insert(np.random.rand(1000, 128), metadata=[{"n": i} for i in range(1000)])
results = vectors.search(np.random.rand(128), k=5, filter={"n": {"$lt": 100}})
```

## Searching

```python
docs.search_text("tropical fruit", k=5)                    # semantic (vector) search
docs.search_text("potassium", k=5, mode="keyword")         # BM25 keyword search
docs.search_text("cheap tropical", k=5, mode="hybrid")     # vector + BM25 with rank fusion
docs.search_text("tropical", k=5, rerank=True)             # rerank with a local cross-encoder
docs.search_text("tropical", k=5, rerank=lambda q, texts: my_scores(q, texts))
```

Vector mode returns distances (lower is better). Keyword, hybrid and reranked searches return
relevance scores (higher is better). `hybrid_alpha` (0-1) sets the weight of the vector ranking.

### Filters

Filters work the same way in `search`, `search_text`, `query`, `get` and `delete`, as dicts or strings:

```python
docs.search_text("fruit", filter={"category": {"$in": ["tropical", "citrus"]}, "price": {"$lt": 4}})
docs.search_text("fruit", filter="category in ['tropical', 'citrus'] and price < 4")
docs.search_text("fruit", filter="details.origin == 'IN' or tags contains 'sale'")  # nested + lists
docs.search_text("fruit", where_document={"$contains": "seed"})                     # document text
```

Operators: `$eq $ne $gt $gte $lt $lte $in $nin $exists $regex $contains $not_contains $size $not`
and `$and $or $nor $not`. Several keys in one dict are ANDed together. String expressions support
`== != > >= < <= in, not in, contains, exists, matches, and, or, not` and parentheses.

## ChromaDB compatibility

```python
import octanedb.compat as chromadb          # instead of: import chromadb

client = chromadb.PersistentClient(path="./db")
collection = client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
collection.add(ids=["a", "b"], documents=["red apples", "yellow bananas"],
               metadatas=[{"color": "red"}, {"color": "yellow"}])
collection.query(query_texts=["banana"], n_results=1, where={"color": "yellow"})
collection.get(where={"color": "red"}, include=["documents", "embeddings"])
collection.upsert(...); collection.update(...); collection.delete(where={...}); collection.peek()
client.close()
```

Move existing data over (embeddings are copied, not recomputed):

```bash
octanedb import-chroma ./chroma_data ./my_db --embedding-model all-MiniLM-L6-v2
```

Custom embedding functions are any callable `fn(texts) -> vectors`, including ChromaDB
embedding functions: `db.create_collection("docs", embedding_function=my_fn)`.

## Persistence and durability

```python
db = OctaneDB(storage_path="./my_db")              # loads ./my_db if it exists
db.save()                                          # checkpoint now (otherwise on close)
db.close()

reader = OctaneDB(storage_path="./my_db", read_only=True)   # safe alongside a writer
```

* **Write-ahead log**: each write is appended and fsync'ed before it returns. After a crash,
  the log is replayed and a torn final record is discarded. `fsync=False` speeds up bulk loads.
* **Atomic snapshots**: written to a temp file and renamed into place, so the previous snapshot
  survives any failure. Datasets carry Fletcher-32 checksums.
* **Locking**: a second writer gets `DatabaseLockedError` instead of corrupting data.
* **Tools**: `octanedb verify ./my_db`, `octanedb repair ./my_db`, `octanedb compact ./my_db`,
  `octanedb migrate old_database.h5`.

## Embedding models, offline use and configuration

```python
db = OctaneDB(
    storage_path="./my_db",
    embedding_model="all-MiniLM-L6-v2",
    embedding_options={"device": "cpu", "offline": True, "backend": "onnx"},
)
```

```bash
octanedb models pull all-MiniLM-L6-v2                                       # once, while online
octanedb models pull cross-encoder/ms-marco-MiniLM-L-6-v2 --reranker
octanedb models list
```

`OCTANEDB_OFFLINE=1` (or `HF_HUB_OFFLINE=1`) enables offline mode globally. A local model
directory can be passed as the model name. Models are shared between collections and freed
with `octanedb.clear_model_cache()`.

Configure everything in one file and open it with `OctaneDB.from_config("octanedb.toml")`:

```toml
[database]
storage_path = "./data"
quantization = "float16"      # None, "float16" or "int8"
backend = "auto"              # "auto", "python" or "hnswlib"

[embedding]
model = "all-MiniLM-L6-v2"
offline = true

[collections.docs]
metadata = { "hnsw:space" = "cosine" }
```

## Tuning

| Option | Effect |
|---|---|
| `ef_search` (default 100) | Higher means better recall and slower queries. Also settable per query: `search(..., ef=400)` |
| `m`, `ef_construction` | Graph degree and build effort (defaults 16 / 200) |
| `brute_force_threshold` (default 10,000) | Collections or filtered subsets up to this size are searched exactly; this is faster than a graph at that scale |
| `quantization` | `"float16"` (2x smaller, near-lossless) or `"int8"` (4x smaller) |
| `index_type="flat"` | Always exact search |
| `distance_metric` | `cosine`, `euclidean`/`l2`, `dot`/`ip`, `manhattan`, `chebyshev` |

## Benchmarks

Measured with `octanedb benchmark` (synthetic clustered vectors, 100 queries, k=10, recall
measured against exact search) in a Linux cloud container. Run it on your own hardware:

| Setup | Index build | Query latency | Recall@10 | Vector memory |
|---|---|---|---|---|
| 20,000 x 384, hnswlib | 1.9 s | 0.32 ms | 1.00 | 31 MB |
| 20,000 x 384, hnswlib, `int8` | 1.9 s | 0.33 ms | 1.00 | 8 MB |
| 5,000 x 384, pure-Python HNSW | 21.6 s | 1.8 ms | 1.00 | 7.8 MB |

```bash
octanedb benchmark --count 20000 --dimension 384
octanedb benchmark --count 20000 --dimension 384 --data random --ef 400   # worst case: uniform noise
python benchmark_octanedb.py --vectors 10000 --dimension 384
```

Uniform random vectors are a worst case for every approximate index in high dimensions.
On them, raise `ef_search` (recall@10 at 384 dims goes from about 0.36 at `ef=100` to about 0.73 at `ef=400`).

## Command line

```bash
octanedb info                                   # version and optional components
octanedb create ./my_db --name docs --model all-MiniLM-L6-v2
octanedb inspect ./my_db
octanedb search ./my_db --collection docs --text "fruit" -k 5 --where "price < 3" --mode hybrid
octanedb verify ./my_db        # exit code 1 if anything is damaged
octanedb repair ./my_db        # recover readable data, keep a backup of the old snapshot
octanedb compact ./my_db
octanedb migrate ./old.h5
octanedb import-chroma ./chroma_dir ./my_db
octanedb benchmark --count 10000 --dimension 128
```

Add `--json` to any command for machine-readable output.

## Architecture

```
OctaneDB (core.py)            collections, lock, WAL replay, checkpoints, close()
├── Collection                 ids <-> labels, metadata, documents, Chroma API, search
│   ├── VectorStore (index.py) growable float32/float16/int8 array, tombstones, vectorised distances
│   ├── HNSW graph             PythonHNSWGraph (incremental) or HnswlibGraph (optional)
│   ├── BM25Index              incremental keyword index, rank fusion for hybrid search
│   └── filters.py             dict / string / callable filters, compiled once per query
├── embeddings.py              lazy, cached sentence-transformers models; offline; rerankers
├── wal.py + locking.py        write-ahead log with CRC32 framing; inter-process file lock
├── storage.py                 atomic, checksummed HDF5 snapshots; v1 reader; verify / repair
├── compat.py                  ChromaDB-style PersistentClient / EphemeralClient
└── cli.py                     octanedb command
```

## Upgrading from 1.0.x

* `storage_path` is now a database directory that is loaded on open and saved on `close()`.
  Older `.h5` files open with `OctaneDB.load(path)` and are upgraded on the next save.
* Filters are actually applied now. Invalid filters raise `FilterError`.
* Unknown constructor arguments raise `TypeError` instead of being ignored.
* `storage_mode="persistent"` without `storage_path` raises instead of silently running in memory.
* Documents are read with `get_document(id)` or `get(...)`. They are not copied into metadata.

## Development

```bash
git clone https://github.com/RijinRaju/octanedb.git
cd octanedb
pip install -e ".[dev,fast]"
pytest
```

## License

MIT - see [LICENSE](LICENSE).

## Acknowledgments

- HNSW: Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using
  Hierarchical Navigable Small World graphs* (2018)
- [sentence-transformers](https://www.sbert.net/), [hnswlib](https://github.com/nmslib/hnswlib), HDF5/h5py, NumPy

## Development note

This codebase was developed with substantial assistance from large language models, including
the core algorithms, the storage layer and the documentation.
