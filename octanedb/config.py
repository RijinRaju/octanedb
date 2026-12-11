"""
Configure a whole database from one file.

Example ``octanedb.toml``::

    [database]
    storage_path = "./data"          # relative to this file
    distance_metric = "cosine"
    quantization = "float16"         # None, "float16" or "int8"
    backend = "auto"                 # "auto", "python" or "hnswlib"

    [embedding]
    model = "all-MiniLM-L6-v2"
    device = "cpu"
    offline = true                   # never download at runtime
    backend = "onnx"                 # run the model with ONNX Runtime

    [collections.docs]
    metadata = { "hnsw:space" = "cosine" }

    [collections.images]
    dimension = 512
    embedding_model = ""             # raw vectors only

JSON files with the same structure work too. Open with
``OctaneDB.from_config("octanedb.toml")``.
"""

import json
from pathlib import Path
from typing import Any, Dict, Union

_SECTIONS = {"database", "embedding", "collections"}


def _load_toml(path: Path) -> Dict[str, Any]:
    try:
        import tomllib  # type: ignore  # Python 3.11+
    except ImportError:  # pragma: no cover - older Pythons
        try:
            import tomli as tomllib  # type: ignore
        except ImportError as exc:
            raise ImportError("Reading TOML on Python < 3.11 needs `pip install tomli`") from exc
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def load_config(config: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Read a config file (TOML or JSON) or validate a dict."""
    if isinstance(config, dict):
        data = dict(config)
        base = None
    else:
        path = Path(config).expanduser()
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text())
        else:
            data = _load_toml(path)
        base = path.parent
    unknown = set(data) - _SECTIONS
    if unknown:
        raise ValueError(f"Unknown config section(s): {', '.join(sorted(unknown))}")
    database = dict(data.get("database", {}))
    if base is not None and database.get("storage_path"):
        storage = Path(database["storage_path"]).expanduser()
        if not storage.is_absolute():
            database["storage_path"] = str((base / storage).resolve())
    data["database"] = database
    return data


def open_from_config(config: Union[str, Path, Dict[str, Any]], **overrides: Any) -> Any:
    """Create (or open) a database and its collections from a config."""
    from .core import OctaneDB

    data = load_config(config)
    db_options = dict(data["database"])
    embedding = dict(data.get("embedding", {}))
    if "model" in embedding:
        db_options.setdefault("embedding_model", embedding.pop("model") or None)
    if embedding:
        merged = dict(db_options.get("embedding_options", {}))
        merged.update(embedding)
        db_options["embedding_options"] = merged
    db_options.update(overrides)
    db = OctaneDB(**db_options)
    try:
        for name, options in (data.get("collections") or {}).items():
            options = dict(options or {})
            if options.get("embedding_model") == "":
                options["embedding_model"] = None
            db.get_or_create_collection(name, **options)
    except Exception:
        db.close()
        raise
    return db
