from __future__ import annotations

import importlib
import importlib.metadata
import site
import sqlite3
import sys
import tempfile
from pathlib import Path


CRITICAL_MODULES = (
    ("pydantic", "pydantic"),
    ("pydantic_core", "pydantic-core"),
    ("chromadb", "chromadb"),
    ("streamlit", "streamlit"),
    ("openai", "openai"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("fitz", "pymupdf"),
    ("docx", "python-docx"),
    ("reportlab", "reportlab"),
)


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    expected_prefix = project_root / ".venv"
    print(f"Python: {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")
    print(f"Prefix: {sys.prefix}")
    print(f"Base prefix: {sys.base_prefix}")
    print(f"In project venv: {Path(sys.prefix).resolve() == expected_prefix.resolve()}")
    print(f"Site packages: {site.getsitepackages()}")

    for module_name, distribution_name in CRITICAL_MODULES:
        module = importlib.import_module(module_name)
        version = importlib.metadata.version(distribution_name)
        module_file = getattr(module, "__file__", "")
        print(f"{module_name}: {version} ({module_file})")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary_directory:
        temp_root = Path(temporary_directory)
        _check_sqlite(temp_root)
        _check_chroma(temp_root)

    print("Environment check passed.")
    return 0


def _check_sqlite(temp_root: Path) -> None:
    from src.database import initialize_database

    database_path = temp_root / "database" / "environment_check.db"
    initialize_database(database_path)
    with sqlite3.connect(database_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    required = {"documents", "document_sections", "knowledge_chunks", "chunk_embeddings", "index_state", "schema_migrations"}
    missing = required - tables
    if missing:
        raise RuntimeError(f"SQLite initialization missing tables: {sorted(missing)}")
    print("SQLite migrations: ok")


def _check_chroma(temp_root: Path) -> None:
    import chromadb
    from chromadb.api.client import SharedSystemClient
    from chromadb.config import Settings

    chroma_path = temp_root / "chroma"
    local_settings = Settings(
        chroma_api_impl="chromadb.api.rust.RustBindingsAPI",
        chroma_server_host=None,
        chroma_server_http_port=None,
        is_persistent=True,
        persist_directory=str(chroma_path),
    )
    client = chromadb.PersistentClient(path=str(chroma_path), settings=local_settings)
    collection = client.get_or_create_collection("environment_check")
    print(f"Chroma persistent client: ok ({collection.count()} vectors)")
    SharedSystemClient.clear_system_cache()


if __name__ == "__main__":
    raise SystemExit(main())
