from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr, field_serializer, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Field(default=PROJECT_ROOT)
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    documents_dir: Path = Field(default=PROJECT_ROOT / "data" / "documents")
    chroma_dir: Path = Field(default=PROJECT_ROOT / "data" / "chroma")
    database_dir: Path = Field(default=PROJECT_ROOT / "data" / "database")
    exports_dir: Path = Field(default=PROJECT_ROOT / "data" / "exports")

    openai_api_key: SecretStr | None = Field(default=None, repr=False)
    openai_chat_model: str = Field(default="gpt-4.1-mini")
    openai_generation_model: str = Field(default="gpt-4.1-mini")
    openai_embedding_model: str = Field(default="text-embedding-3-small")
    generation_provider: str = Field(default="ollama")
    embedding_provider: str = Field(default="ollama")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_generation_model: str = Field(default="qwen3:14b")
    ollama_embedding_model: str = Field(default="bge-m3:latest")
    max_upload_size_mb: int = Field(default=25)

    @field_validator("openai_generation_model", "openai_embedding_model", "ollama_generation_model", "ollama_embedding_model")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Configured model names must not be blank.")
        return cleaned

    @field_validator("generation_provider", "embedding_provider")
    @classmethod
    def validate_provider_name(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in {"openai", "ollama"}:
            raise ValueError("Provider must be either 'openai' or 'ollama'.")
        return cleaned

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            raise ValueError("OLLAMA_BASE_URL must not be blank.")
        return cleaned

    @field_validator("max_upload_size_mb")
    @classmethod
    def validate_max_upload_size_mb(cls, value: int) -> int:
        if value < 1:
            raise ValueError("MAX_UPLOAD_SIZE_MB must be at least 1.")
        return value

    @property
    def openai_api_configured(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())

    @property
    def generation_model(self) -> str:
        if self.generation_provider == "ollama":
            return self.ollama_generation_model
        return self.openai_generation_model

    @property
    def embedding_model(self) -> str:
        if self.embedding_provider == "ollama":
            return self.ollama_embedding_model
        return self.openai_embedding_model

    @field_serializer("openai_api_key", when_used="json")
    def serialize_openai_api_key(self, value: SecretStr | None) -> str | None:
        if value is None:
            return None
        return "**********"

    def required_data_directories(self) -> dict[str, Path]:
        return {
            "data": self.data_dir,
            "documents": self.documents_dir,
            "chroma": self.chroma_dir,
            "database": self.database_dir,
            "exports": self.exports_dir,
        }

    def openai_configuration_status(self) -> dict[str, bool]:
        return {
            "OPENAI_API_KEY": self.openai_api_configured,
            "OPENAI_GENERATION_MODEL": bool(self.openai_generation_model.strip()),
            "OPENAI_EMBEDDING_MODEL": bool(self.openai_embedding_model.strip()),
        }

    def ai_provider_configuration_status(self) -> dict[str, str]:
        status = {
            "Generation Provider": self.generation_provider,
            "Generation Model": self.generation_model,
            "Embedding Provider": self.embedding_provider,
            "Embedding Model": self.embedding_model,
        }
        if self.generation_provider == "ollama" or self.embedding_provider == "ollama":
            status["Ollama Base URL"] = self.ollama_base_url
        if self.generation_provider == "openai" or self.embedding_provider == "openai":
            status["OpenAI API Key"] = "configured" if self.openai_api_configured else "not configured"
        return status


def get_settings() -> Settings:
    return Settings()


def initialize_data_directories(settings: Settings | None = None) -> dict[str, bool]:
    active_settings = settings or get_settings()
    directory_status: dict[str, bool] = {}

    for name, directory in active_settings.required_data_directories().items():
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"Unable to create required data directory '{name}': {directory}") from exc

        if not directory.is_dir():
            raise RuntimeError(f"Required data path is not a directory '{name}': {directory}")

        directory_status[name] = True

    return directory_status
