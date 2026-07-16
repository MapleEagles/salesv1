from __future__ import annotations

from src.config import Settings


def test_settings_loads_without_error() -> None:
    settings = Settings(_env_file=None)

    assert settings.project_root.name == "adhesive-engineer"
    assert settings.data_dir.name == "data"


def test_missing_api_key_does_not_crash(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    settings = Settings(_env_file=None)

    assert settings.openai_api_configured is False


def test_api_key_is_not_exposed_in_string_output() -> None:
    secret_value = "sk-test-secret-value"
    settings = Settings(openai_api_key=secret_value, _env_file=None)

    assert secret_value not in str(settings)
    assert secret_value not in settings.model_dump_json()
