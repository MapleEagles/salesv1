from __future__ import annotations

from pathlib import Path

from src.config import Settings, initialize_data_directories


def make_settings(project_root: Path) -> Settings:
    data_dir = project_root / "data"
    return Settings(
        _env_file=None,
        project_root=project_root,
        data_dir=data_dir,
        documents_dir=data_dir / "documents",
        chroma_dir=data_dir / "chroma",
        database_dir=data_dir / "database",
        exports_dir=data_dir / "exports",
    )


def test_missing_directories_are_created(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    status = initialize_data_directories(settings)

    assert all(status.values())
    assert settings.documents_dir.is_dir()
    assert settings.chroma_dir.is_dir()
    assert settings.database_dir.is_dir()
    assert settings.exports_dir.is_dir()


def test_existing_directories_are_not_deleted_or_overwritten(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    settings.documents_dir.mkdir(parents=True)
    existing_file = settings.documents_dir / "existing.pdf"
    existing_file.write_text("placeholder", encoding="utf-8")

    status = initialize_data_directories(settings)

    assert status["documents"] is True
    assert existing_file.read_text(encoding="utf-8") == "placeholder"


def test_all_required_directories_are_created_successfully(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    initialize_data_directories(settings)

    for directory in settings.required_data_directories().values():
        assert directory.exists()
        assert directory.is_dir()
