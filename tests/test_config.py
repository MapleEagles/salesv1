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


def test_generation_model_loads_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_GENERATION_MODEL", "gpt-generation-test")

    settings = Settings(_env_file=None)

    assert settings.openai_generation_model == "gpt-generation-test"


def test_blank_generation_model_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_GENERATION_MODEL", "   ")

    try:
        Settings(_env_file=None)
    except ValueError as exc:
        assert "OpenAI model names must not be blank" in str(exc)
    else:
        raise AssertionError("Blank OPENAI_GENERATION_MODEL should be rejected.")


def test_openai_configuration_status_reports_required_values(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_GENERATION_MODEL", "gpt-generation-test")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    settings = Settings(_env_file=None)

    assert settings.openai_configuration_status() == {
        "OPENAI_API_KEY": False,
        "OPENAI_GENERATION_MODEL": True,
        "OPENAI_EMBEDDING_MODEL": True,
    }
