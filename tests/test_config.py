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
        assert "Configured model names must not be blank" in str(exc)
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


def test_provider_defaults_are_local_ollama() -> None:
    settings = Settings(_env_file=None)

    assert settings.generation_provider == "ollama"
    assert settings.embedding_provider == "ollama"
    assert settings.generation_model == "qwen3:14b"
    assert settings.embedding_model == "bge-m3:latest"


def test_provider_names_are_lowercase_and_validated() -> None:
    settings = Settings(generation_provider="OpenAI", embedding_provider="OLLAMA", _env_file=None)

    assert settings.generation_provider == "openai"
    assert settings.embedding_provider == "ollama"

    try:
        Settings(generation_provider="bad", _env_file=None)
    except ValueError as exc:
        assert "Provider must be either" in str(exc)
    else:
        raise AssertionError("Invalid provider should be rejected.")


def test_ollama_configuration_does_not_require_openai_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(generation_provider="ollama", embedding_provider="ollama", _env_file=None)

    status = settings.ai_provider_configuration_status()

    assert "OpenAI API Key" not in status
    assert status == {
        "Generation Provider": "ollama",
        "Generation Model": "qwen3:14b",
        "Embedding Provider": "ollama",
        "Embedding Model": "bge-m3:latest",
        "Ollama Base URL": "http://127.0.0.1:11434",
    }


def test_ai_provider_status_reports_openai_values_without_booleans(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    settings = Settings(
        generation_provider="openai",
        embedding_provider="openai",
        openai_generation_model="gpt-4.1-mini",
        openai_embedding_model="text-embedding-3-small",
        _env_file=None,
    )

    status = settings.ai_provider_configuration_status()

    assert status["Generation Provider"] == "openai"
    assert status["Generation Model"] == "gpt-4.1-mini"
    assert status["Embedding Provider"] == "openai"
    assert status["Embedding Model"] == "text-embedding-3-small"
    assert status["OpenAI API Key"] == "configured"
    assert all(not isinstance(value, bool) for value in status.values())
