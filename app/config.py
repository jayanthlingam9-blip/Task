from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    llm_model_name: str = "openai/gpt-oss-120b"
    embedding_model_name: str = "text-embedding-3-small"
    vector_store_directory: Path = PROJECT_ROOT / "data" / "chroma"


settings = Settings()