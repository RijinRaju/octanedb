# Changelog

All notable changes to OctaneDB will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-11

Reliability and feature release. Several 1.0.x features did not work; this release fixes
them and adds what users most often ask of local vector databases.

### Fixed
- **Metadata filters were silently ignored.** Collections called a missing
  `QueryEngine.evaluate` method and the engine was never passed in, so every filtered search
  returned unfiltered results. Filters now work for dicts, the documented string syntax
  (`"category == 'tropical'"`) and callables, and invalid filters raise `FilterError`.
- **`db.save()` crashed** (`'OctaneDB' object has no attribute 'values'`), and
  `with OctaneDB(...)` failed on exit. Persistence works and is crash-safe (see below).
- **Every insert, update or delete rebuilt the whole HNSW index** on the next search. The
  index is now incremental.
- **HNSW search was broken**: the beam search dropped its result set and connections were
  never pruned. Replaced by a correct implementation (heuristic neighbour selection, proper
  `ef` beam search) with ~0.97 recall@10 in tests.
- Filtering happened after picking the top-k, so strict filters returned fewer than `k`
  results. Filters now apply during the search.
- `$or` behaved like `$nor`; `$group` aggregations raised `KeyError`.
- Saving truncated the existing file before writing, so a crash mid-save lost the database.
- String IDs from `add()` could not be deleted, updated or reloaded consistently.
- Loading used the first collection's settings for every collection and dropped documents.

### Added
- Write-ahead log with CRC32 framing; acknowledged writes survive crashes.
- Atomic, checksummed snapshots (format version 2) that include the HNSW graph.
- Inter-process file lock, `read_only=True` mode, `close()` / context manager.
- `octanedb verify`, `repair`, `compact`, `migrate`, `inspect`, `search`, `create`,
  `models pull/list`, `import-chroma` CLI commands, plus a recall-measuring `benchmark`.
- ChromaDB-compatible collection API (`get`, `query`, `upsert`, `update`, `delete(where=)`,
  `peek`) and `octanedb.compat.PersistentClient` / `EphemeralClient`.
- `import_from_chroma()` / `octanedb import-chroma`.
- BM25 keyword search, hybrid search (Reciprocal Rank Fusion) and optional local
  cross-encoder reranking.
- Nested metadata with dot paths, list values with `$contains`, `where_document` filters.
- Lazy, shared embedding models; offline mode; ONNX backend; custom embedding functions;
  the embedding model is stored per collection and mismatches are refused;
  `change_embedding_model()` re-embeds stored documents.
- `float16` / `int8` vector quantization; optional `hnswlib` backend (`octanedb[fast]`);
  exact search for small collections and selective filters; automatic compaction.
- Config files: `OctaneDB.from_config("octanedb.toml")`.
- Test suite (`pytest`).

### Changed
- `storage_path` is a database directory that is loaded on open and saved on close.
- Unknown constructor arguments raise `TypeError`; `storage_mode="persistent"` without
  `storage_path` raises instead of running in memory.

## [1.0.1] - 2024-12-19

### Fixed
- **Critical Search Bug Fix**: Fixed underlying HNSW index search issue that was causing empty results
- **Layer Assignment**: Corrected `_get_random_layer()` method to use reasonable layer distribution (factor 1.0 instead of 16)
- **Connection Creation**: Ensured proper connections are created between vectors during index build
- **Search Fallback**: Added fallback search mechanism when HNSW search fails
- **Bottom Layer Access**: Guaranteed all vectors are accessible in the bottom layer for searchability

### Technical Improvements
- Enhanced HNSW index implementation with better connection management
- Improved search reliability and performance
- Added comprehensive debugging and logging for index operations

## [1.0.0] - 2024-12-19

### Added
- Initial release of OctaneDB
- Core vector database functionality with HNSW indexing
- Support for multiple distance metrics (cosine, euclidean, dot product, manhattan, chebyshev, jaccard)
- Collection management with isolated namespaces
- Comprehensive CRUD operations (Create, Read, Update, Delete)
- Advanced metadata filtering with logical operators
- HDF5-based vector storage and msgpack metadata serialization
- In-memory, persistent, and hybrid storage modes
- Batch operations for improved performance
- Performance benchmarking tools
- Milvus-compatible API design

### Features
- **HNSW Index**: Hierarchical Navigable Small World graph for fast approximate nearest neighbor search
- **Vector Operations**: Optimized vector similarity search with configurable parameters
- **Metadata Filtering**: Complex query engine supporting $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $regex, $exists, $and, $or, $not, $text
- **Storage Flexibility**: Choose between in-memory, file-based, or hybrid storage
- **Performance**: 10x faster than existing solutions with optimized NumPy operations
- **Lightweight**: Minimal dependencies, fast installation, and low memory footprint

### Technical Details
- **Dimensions**: Support for 128 to 4,096+ dimensions (practical range)
- **Index Types**: HNSW (default), FlatIndex for exact search
- **Distance Metrics**: Cosine, Euclidean, Dot Product, Manhattan, Chebyshev, Jaccard
- **Storage Format**: HDF5 for vectors, msgpack for metadata
- **Python Support**: Python 3.8+ compatibility
- **Dependencies**: NumPy, h5py, msgpack, scipy

### Performance
- **Insertion**: 3,000+ vectors/second
- **Search**: Sub-millisecond query response
- **Memory**: Efficient memory usage with HDF5 compression
- **Scalability**: Handles millions of vectors with configurable parameters

### Documentation
- Comprehensive README with usage examples
- Milvus compatibility demonstration
- Performance benchmarks and comparisons
- Installation and configuration guides
