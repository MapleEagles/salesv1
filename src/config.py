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
    max_upload_size_mb: int = Field(default=25)

    @field_validator("openai_generation_model", "openai_embedding_model")
    @classmethod
    def validate_openai_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("OpenAI model names must not be blank.")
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
