from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from dotenv import dotenv_values, load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOTENV_PATH = PROJECT_ROOT / ".env"
MISSING_OPENAI_API_KEY_MESSAGE = (
    "No OpenAI API key is configured. Set OPENAI_API_KEY in the current environment, "
    "Streamlit secrets, or the project .env file, then restart the app."
)


class ApiKeySource(str, Enum):
    ENVIRONMENT = "environment"
    STREAMLIT_SECRETS = "streamlit_secrets"
    DOTENV = "dotenv"
    MISSING = "missing"


@dataclass(frozen=True)
class ApiKeyResolution:
    configured: bool
    source: ApiKeySource
    _value: str | None = None

    def __repr__(self) -> str:
        return f"ApiKeyResolution(configured={self.configured!r}, source={self.source!r})"

    def secret_value(self) -> str | None:
        return self._value


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str = "ollama"
    model_name: str = "bge-m3:latest"
    base_url: str = "http://127.0.0.1:11434"
    batch_size: int = 64
    retry_count: int = 3
    timeout_seconds: float = 30.0


def resolve_openai_api_key() -> ApiKeyResolution:
    environment_value = os.getenv("OPENAI_API_KEY")
    if environment_value and environment_value.strip():
        return ApiKeyResolution(True, ApiKeySource.ENVIRONMENT, environment_value.strip())

    streamlit_value = _streamlit_secret("OPENAI_API_KEY")
    if streamlit_value and streamlit_value.strip():
        load_dotenv(DOTENV_PATH, override=False)
        return ApiKeyResolution(True, ApiKeySource.STREAMLIT_SECRETS, streamlit_value.strip())

    load_dotenv(DOTENV_PATH, override=False)
    dotenv_value = dotenv_values(DOTENV_PATH).get("OPENAI_API_KEY") if DOTENV_PATH.exists() else None
    if dotenv_value and dotenv_value.strip():
        return ApiKeyResolution(True, ApiKeySource.DOTENV, dotenv_value.strip())

    return ApiKeyResolution(False, ApiKeySource.MISSING, None)


def openai_api_diagnostics() -> dict[str, str]:
    resolution = resolve_openai_api_key()
    source_labels = {
        ApiKeySource.ENVIRONMENT: "Environment variable",
        ApiKeySource.STREAMLIT_SECRETS: "Streamlit secrets",
        ApiKeySource.DOTENV: ".env file",
        ApiKeySource.MISSING: "Missing",
    }
    return {
        "OpenAI API configured": "Configured" if resolution.configured else "Not configured",
        "Source": source_labels[resolution.source],
    }


def get_embedding_config() -> EmbeddingConfig:
    load_dotenv(DOTENV_PATH, override=False)
    provider = (os.getenv("EMBEDDING_PROVIDER", "ollama") or "ollama").strip().lower()
    if provider not in {"openai", "ollama"}:
        raise RuntimeError("EMBEDDING_PROVIDER must be either 'openai' or 'ollama'.")
    if provider == "openai":
        model_name = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small") or "text-embedding-3-small"
    else:
        model_name = os.getenv("OLLAMA_EMBEDDING_MODEL", "bge-m3:latest") or "bge-m3:latest"
    cleaned_model_name = model_name.strip()
    if not cleaned_model_name:
        raise RuntimeError("Configured embedding model must not be blank.")
    base_url = (os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434") or "http://127.0.0.1:11434").strip().rstrip("/")
    if not base_url:
        raise RuntimeError("OLLAMA_BASE_URL must not be blank.")
    return EmbeddingConfig(
        provider=provider,
        model_name=cleaned_model_name,
        base_url=base_url,
        batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "64")),
        retry_count=int(os.getenv("EMBEDDING_RETRY_COUNT", "3")),
        timeout_seconds=float(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "30")),
    )


def _streamlit_secret(name: str) -> str | None:
    try:
        import streamlit as st
    except ImportError:
        return None
    try:
        from streamlit.errors import StreamlitSecretNotFoundError
    except ImportError:
        secret_not_found_errors: tuple[type[BaseException], ...] = ()
    else:
        secret_not_found_errors = (StreamlitSecretNotFoundError,)
    handled_errors = (AttributeError, KeyError, RuntimeError) + secret_not_found_errors
    try:
        value = st.secrets.get(name)
    except handled_errors:
        return None
    if value is None:
        return None
    return str(value)
