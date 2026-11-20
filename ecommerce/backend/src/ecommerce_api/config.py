"""Validated settings supplied through the e-commerce process environment."""

from typing import Literal, Self

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

Environment = Literal["development", "test", "production"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ECOMMERCE_", extra="ignore", hide_input_in_errors=True
    )

    environment: Environment = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_file: str | None = "logs/ecommerce.log"
    log_max_bytes: int = Field(default=5_000_000, ge=1024)
    log_backup_count: int = Field(default=3, ge=1, le=20)
    llm_log_responses: bool | None = None
    llm_log_response_max_chars: int = Field(default=8000, ge=100, le=64000)
    db_host: str = "127.0.0.1"
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str | None = None
    db_user: str | None = None
    db_password: SecretStr | None = None
    app_db_user: str | None = None
    app_db_password: SecretStr | None = None
    db_sslmode: Literal["disable", "prefer", "require", "verify-ca", "verify-full"] = "prefer"
    db_connect_timeout: int = Field(default=5, ge=1, le=15)
    support_api_url: str = "http://127.0.0.1:8001"
    support_timeout_seconds: int = Field(default=10, ge=1, le=60)
    google_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GOOGLE_API_KEY", "ECOMMERCE_GOOGLE_API_KEY")
    )
    llm_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: int = Field(default=45, ge=5, le=120)

    @property
    def log_model_responses(self) -> bool:
        if self.llm_log_responses is not None:
            return self.llm_log_responses
        return self.environment == "development"

    @model_validator(mode="after")
    def validate_runtime_credentials(self) -> Self:
        if bool(self.app_db_user) != bool(self.app_db_password):
            raise ValueError("APP_DB_USER and APP_DB_PASSWORD must be configured together")
        return self

    @property
    def database_configured(self) -> bool:
        return bool(self.db_name and self.db_user and self.db_password)

    def database_url(self, *, migration: bool = False) -> URL:
        """Build from components so punctuation in passwords requires no URL encoding."""
        if not self.database_configured:
            raise ValueError("Local database settings are incomplete")
        user = self.db_user if migration else (self.app_db_user or self.db_user)
        password = self.db_password if migration else (self.app_db_password or self.db_password)
        assert password is not None
        return URL.create(
            "postgresql+psycopg",
            username=user,
            password=password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )
