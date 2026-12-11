#!/usr/bin/env python3
"""
OctaneDB command line interface.

    octanedb info
    octanedb inspect ./my_db
    octanedb create ./my_db --name docs --model all-MiniLM-L6-v2
    octanedb search ./my_db --collection docs --text "fruit" -k 5 --where "category == 'tropical'"
    octanedb verify ./my_db
    octanedb repair ./my_db
    octanedb compact ./my_db
    octanedb migrate ./old_database.h5
    octanedb models pull all-MiniLM-L6-v2
    octanedb models list
    octanedb import-chroma ./chroma_dir ./my_db
    octanedb benchmark --count 10000 --dimension 128
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import __version__


def _print(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))
        return
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                print(f"{key}:")
                print("  " + json.dumps(value, indent=2, default=str).replace("\n", "\n  "))
            else:
                print(f"{key}: {value}")
    else:
        print(data)


def _parse_where(text: Optional[str]) -> Any:
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    return stripped


def _open(path: str, read_only: bool = False, **kwargs: Any) -> Any:
    from .core import OctaneDB

    return OctaneDB(storage_path=path, read_only=read_only, **kwargs)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def cmd_info(args: argparse.Namespace) -> int:
    def available(module: str) -> bool:
        try:
            __import__(module)
            return True
        except Exception:
            return False

    _print({
        "octanedb": __version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "hnswlib (fast index)": available("hnswlib"),
        "sentence-transformers (embeddings)": available("sentence_transformers"),
        "onnxruntime (onnx backend)": available("onnxruntime"),
        "chromadb (import-chroma)": available("chromadb"),
    }, args.json)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    db = _open(args.path, read_only=True, enable_text_embeddings=False)
    try:
        report: Dict[str, Any] = {"path": args.path, "collections": {}}
        for name in db.list_collections():
            info = db.get_collection_info(name)
            info.pop("stats", None)
            report["collections"][name] = info
        _print(report, args.json)
    finally:
        db.close()
    return 0


def cmd_create(args: argparse.Namespace) -> int:
    with _open(args.path) as db:
        options: Dict[str, Any] = {"distance_metric": args.metric}
        if args.dimension:
            options["dimension"] = args.dimension
        if args.model:
            options["embedding_model"] = args.model
        if args.quantization:
            options["quantization"] = args.quantization
        if args.index:
            options["index_type"] = args.index
        collection = db.create_collection(args.name, **options)
        print(f"Created collection '{collection.name}' in {args.path}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    db = _open(args.path, read_only=True)
    try:
        collection = db.get_collection(args.collection)
        where = _parse_where(args.where)
        if args.text is not None:
            results = collection.search_text(args.text, k=args.k, filter=where,
                                             include_metadata=True, mode=args.mode)
        elif args.vector is not None:
            vector = np.asarray(json.loads(args.vector), dtype=np.float32)
            results = collection.search(vector, k=args.k, filter=where, include_metadata=True)
        else:
            print("Give --text or --vector", file=sys.stderr)
            return 2
        rows = [{"id": doc_id, "score": score, "metadata": meta,
                 "document": collection.get_document(doc_id)} for doc_id, score, meta in results]
        if args.json:
            _print(rows, True)
        else:
            for i, row in enumerate(rows, 1):
                doc = (row["document"] or "")[:80]
                print(f"{i:>3}. {row['id']}  score={row['score']:.4f}  {row['metadata']}  {doc}")
    finally:
        db.close()
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from .storage import verify_database

    report = verify_database(args.path)
    _print(report, args.json)
    return 0 if report["ok"] else 1


def cmd_repair(args: argparse.Namespace) -> int:
    from .storage import repair_database

    report = repair_database(args.path)
    _print(report, args.json)
    return 0


def cmd_compact(args: argparse.Namespace) -> int:
    with _open(args.path, enable_text_embeddings=False) as db:
        before = _size(Path(args.path))
        reclaimed = db.compact()
    after = _size(Path(args.path))
    _print({"reclaimed_slots": reclaimed, "bytes_before": before, "bytes_after": after}, args.json)
    return 0


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.glob("*") if p.is_file()) if path.exists() else 0


def cmd_migrate(args: argparse.Namespace) -> int:
    from .storage import StoragePaths, read_snapshot

    paths = StoragePaths(args.path)
    if not paths.snapshot.exists():
        print(f"No database found at {args.path}", file=sys.stderr)
        return 1
    _, info = read_snapshot(paths.snapshot)
    old_version = info.get("format_version")
    with _open(args.path, enable_text_embeddings=False) as db:
        db.save()
    print(f"Migrated {paths.snapshot} from format {old_version} to the current format")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from .embeddings import KNOWN_MODEL_DIMENSIONS, list_cached_models, pull_model

    if args.models_command == "pull":
        info = pull_model(args.name, cache_folder=args.cache_folder, reranker=args.reranker,
                          backend=args.backend)
        _print(info, args.json)
        return 0
    cached = list_cached_models()
    if args.json:
        _print({"cached": cached, "recommended": KNOWN_MODEL_DIMENSIONS}, True)
    else:
        print("Cached models:")
        for model in cached or [{"model_name": "(none found)", "size_bytes": 0}]:
            print(f"  {model['model_name']}  {model['size_bytes'] / 1e6:.1f} MB")
        print("Recommended models (dimension):")
        for name, dim in KNOWN_MODEL_DIMENSIONS.items():
            print(f"  {name} ({dim})")
    return 0


def cmd_import_chroma(args: argparse.Namespace) -> int:
    from .chroma_import import import_from_chroma

    with _open(args.target, enable_text_embeddings=False) as db:
        summary = import_from_chroma(args.source, db, collections=args.collections or None,
                                     embedding_model=args.embedding_model,
                                     overwrite=args.overwrite)
    _print({"imported": summary}, args.json)
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .core import OctaneDB

    rng = np.random.default_rng(args.seed)
    if args.data == "random":
        # Uniform Gaussian noise: a worst case for every ANN index in high dimensions.
        vectors = rng.standard_normal((args.count, args.dimension)).astype(np.float32)
        queries = rng.standard_normal((args.queries, args.dimension)).astype(np.float32)
    else:
        # Clustered data, closer to how real embeddings are distributed.
        centers = rng.standard_normal((max(10, args.count // 100), args.dimension))
        def sample(n: int) -> np.ndarray:
            picks = centers[rng.integers(0, len(centers), n)]
            return (picks + 0.35 * rng.standard_normal((n, args.dimension))).astype(np.float32)
        vectors, queries = sample(args.count), sample(args.queries)
    db = OctaneDB(dimension=args.dimension, backend=args.backend, brute_force_threshold=0,
                  quantization=args.quantization, ef_search=args.ef)
    collection = db.create_collection("benchmark")
    exact = db.create_collection("exact", index_type="flat")

    start = time.time()
    collection.insert(vectors)
    insert_time = time.time() - start
    exact.insert(vectors)

    start = time.time()
    collection._build_index()
    index_time = time.time() - start

    start = time.time()
    approx = [collection.search(q, k=10) for q in queries]
    search_time = time.time() - start
    truth = [exact.search(q, k=10) for q in queries]
    recall = np.mean([len({a[0] for a in r} & {t[0] for t in e}) / 10 for r, e in zip(approx, truth)])
    stats = collection.get_stats()
    _print({
        "vectors": args.count,
        "dimension": args.dimension,
        "data": args.data,
        "backend": stats["index_stats"]["backend"],
        "ef_search": args.ef,
        "insert_rate_per_s": round(args.count / max(insert_time, 1e-9)),
        "index_build_s": round(index_time, 3),
        "query_latency_ms": round(1000 * search_time / len(queries), 3),
        "recall_at_10": round(float(recall), 4),
        "vector_memory_mb": round(stats["memory_bytes"] / 1e6, 2),
    }, args.json)
    db.close()
    return 0


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="octanedb",
        description="OctaneDB - a lightweight, fully local vector database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--version", action="version", version=f"octanedb {__version__}")
    parser.add_argument("--json", action="store_true", help="Machine-readable output")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="Machine-readable output")
    sub = parser.add_subparsers(dest="command")
    _add = sub.add_parser

    def add_parser(name: str, **kwargs: Any) -> argparse.ArgumentParser:
        return _add(name, parents=[common], **kwargs)

    sub.add_parser = add_parser  # type: ignore[assignment]

    p = sub.add_parser("info", help="Show version and optional components")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("inspect", help="List collections in a database")
    p.add_argument("path")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("create", help="Create a collection")
    p.add_argument("path")
    p.add_argument("--name", required=True)
    p.add_argument("--dimension", type=int)
    p.add_argument("--metric", default="cosine")
    p.add_argument("--model", help="Embedding model for documents")
    p.add_argument("--quantization", choices=["float16", "int8"])
    p.add_argument("--index", choices=["hnsw", "flat"])
    p.set_defaults(func=cmd_create)

    p = sub.add_parser("search", help="Search a collection")
    p.add_argument("path")
    p.add_argument("--collection", required=True)
    p.add_argument("--text")
    p.add_argument("--vector", help="JSON list of floats")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--where", help="Filter: JSON dict or expression such as \"year >= 2020\"")
    p.add_argument("--mode", default="vector", choices=["vector", "keyword", "hybrid"])
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("verify", help="Check checksums and consistency (exit 1 on problems)")
    p.add_argument("path")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("repair", help="Recover readable data and rewrite a clean snapshot")
    p.add_argument("path")
    p.set_defaults(func=cmd_repair)

    p = sub.add_parser("compact", help="Reclaim space from deleted records")
    p.add_argument("path")
    p.set_defaults(func=cmd_compact)

    p = sub.add_parser("migrate", help="Upgrade a database written by an older OctaneDB")
    p.add_argument("path")
    p.set_defaults(func=cmd_migrate)

    p = sub.add_parser("models", help="Manage local embedding models")
    models = p.add_subparsers(dest="models_command")
    pull = models.add_parser("pull", parents=[common], help="Download a model for offline use")
    pull.add_argument("name")
    pull.add_argument("--reranker", action="store_true", help="The model is a cross-encoder reranker")
    pull.add_argument("--cache-folder")
    pull.add_argument("--backend", choices=["torch", "onnx", "openvino"])
    models.add_parser("list", parents=[common], help="List cached and recommended models")
    p.set_defaults(func=cmd_models, models_command="list")

    p = sub.add_parser("import-chroma", help="Import collections from a ChromaDB directory")
    p.add_argument("source", help="ChromaDB persist directory")
    p.add_argument("target", help="OctaneDB database directory")
    p.add_argument("--collections", nargs="*")
    p.add_argument("--embedding-model", help="Model for future text queries (Chroma default: all-MiniLM-L6-v2)")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_import_chroma)

    p = sub.add_parser("benchmark", help="Measure insert, index and query speed and recall")
    p.add_argument("--count", type=int, default=10000)
    p.add_argument("--dimension", type=int, default=128)
    p.add_argument("--queries", type=int, default=100)
    p.add_argument("--backend", default="auto", choices=["auto", "python", "hnswlib"])
    p.add_argument("--quantization", choices=["float16", "int8"])
    p.add_argument("--ef", type=int, default=100, help="ef_search (higher = better recall, slower)")
    p.add_argument("--data", default="clustered", choices=["clustered", "random"])
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_benchmark)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:  # pragma: no cover
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
