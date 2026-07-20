from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.embedding import config as embedding_config
from src.embedding.config import ApiKeySource, MISSING_OPENAI_API_KEY_MESSAGE
from src.embedding.openai_provider import OpenAIEmbeddingProvider


def clear_openai_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets={}))


def test_environment_variable_has_highest_priority(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OPENAI_API_KEY=dotenv-key\n", encoding="utf-8")
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", dotenv_path)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets={"OPENAI_API_KEY": "secret-key"}))

    resolution = embedding_config.resolve_openai_api_key()

    assert resolution.configured
    assert resolution.source == ApiKeySource.ENVIRONMENT
    assert resolution.secret_value() == "env-key"


def test_streamlit_secrets_used_when_environment_absent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clear_openai_environment(monkeypatch)
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OPENAI_API_KEY=dotenv-key\n", encoding="utf-8")
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", dotenv_path)
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets={"OPENAI_API_KEY": "secret-key"}))

    resolution = embedding_config.resolve_openai_api_key()

    assert resolution.source == ApiKeySource.STREAMLIT_SECRETS
    assert resolution.secret_value() == "secret-key"


def test_dotenv_used_when_environment_and_streamlit_absent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clear_openai_environment(monkeypatch)
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OPENAI_API_KEY=dotenv-key\n", encoding="utf-8")
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", dotenv_path)

    resolution = embedding_config.resolve_openai_api_key()

    assert resolution.source == ApiKeySource.DOTENV
    assert resolution.secret_value() == "dotenv-key"


def test_no_streamlit_installed_continues_to_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delitem(sys.modules, "streamlit", raising=False)
    monkeypatch.setitem(sys.modules, "streamlit", None)
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OPENAI_API_KEY=dotenv-key\n", encoding="utf-8")
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", dotenv_path)

    resolution = embedding_config.resolve_openai_api_key()

    assert resolution.source == ApiKeySource.DOTENV
    assert resolution.secret_value() == "dotenv-key"


def test_no_secrets_toml_continues_to_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class StreamlitSecretNotFoundError(RuntimeError):
        pass

    class RaisingSecrets:
        def get(self, name: str) -> str | None:
            raise StreamlitSecretNotFoundError("No secrets files found.")

    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OPENAI_API_KEY=dotenv-key\n", encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", dotenv_path)
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets=RaisingSecrets()))
    monkeypatch.setitem(
        sys.modules,
        "streamlit.errors",
        SimpleNamespace(StreamlitSecretNotFoundError=StreamlitSecretNotFoundError),
    )

    resolution = embedding_config.resolve_openai_api_key()

    assert resolution.source == ApiKeySource.DOTENV
    assert resolution.secret_value() == "dotenv-key"


def test_secrets_toml_exists_but_key_missing_continues_to_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OPENAI_API_KEY=dotenv-key\n", encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", dotenv_path)
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets={"OTHER_KEY": "value"}))

    resolution = embedding_config.resolve_openai_api_key()

    assert resolution.source == ApiKeySource.DOTENV
    assert resolution.secret_value() == "dotenv-key"


def test_missing_key_is_not_configured(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clear_openai_environment(monkeypatch)
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", tmp_path / ".env")

    resolution = embedding_config.resolve_openai_api_key()

    assert not resolution.configured
    assert resolution.source == ApiKeySource.MISSING


def test_existing_environment_variable_is_not_overwritten(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OPENAI_API_KEY=dotenv-key\n", encoding="utf-8")
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", dotenv_path)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")

    resolution = embedding_config.resolve_openai_api_key()

    assert resolution.secret_value() == "env-key"


def test_raw_key_never_appears_in_repr_or_diagnostics(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret = "sk-test-secret-value"
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", tmp_path / ".env")
    monkeypatch.setenv("OPENAI_API_KEY", secret)

    resolution = embedding_config.resolve_openai_api_key()
    diagnostics = embedding_config.openai_api_diagnostics()

    assert secret not in repr(resolution)
    assert secret not in str(diagnostics)


def test_missing_key_causes_no_retry_and_no_openai_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clear_openai_environment(monkeypatch)
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", tmp_path / ".env")

    def fail_openai_constructor(*args: object, **kwargs: object) -> object:
        raise AssertionError("OpenAI client should not be constructed without a key.")

    monkeypatch.setattr(OpenAIEmbeddingProvider, "_make_client", fail_openai_constructor)
    provider = OpenAIEmbeddingProvider()

    with pytest.raises(RuntimeError, match="No OpenAI API key is configured"):
        provider.embed_batch(["query"])

    assert provider.client is None
    assert MISSING_OPENAI_API_KEY_MESSAGE in str(provider.embed_batch.__globals__["MISSING_OPENAI_API_KEY_MESSAGE"])


def test_openai_callers_use_same_resolver(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(embedding_config, "DOTENV_PATH", tmp_path / ".env")
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setattr(OpenAIEmbeddingProvider, "_make_client", lambda self, api_key: object())

    provider = OpenAIEmbeddingProvider()
    resolution = embedding_config.resolve_openai_api_key()

    assert provider.api_key_resolution.source == resolution.source
    assert provider.api_key_resolution.secret_value() == resolution.secret_value()
