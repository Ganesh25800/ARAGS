from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized application configuration for ARAGS."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="forbid",
        frozen=True,
    )

    # ==========================================
    # Application Configuration
    # ==========================================

    app_name: str = "ARAGS"
    app_version: str = "1.0.0"

    app_env: Literal[
        "development",
        "testing",
        "production",
    ] = "development"

    debug: bool = True

    # ==========================================
    # Server Configuration
    # ==========================================

    host: str = "127.0.0.1"

    port: int = Field(
        default=8000,
        ge=1,
        le=65535,
    )

    # ==========================================
    # Document Configuration
    # ==========================================

    supported_file_types: tuple[Literal["pdf", "txt"], ...] = ("pdf", "txt")

    max_files_per_upload: int = Field(default=2, ge=1)
    max_pdf_pages: int = Field(default=250, ge=1)

    # ==========================================
    # Guest User Configuration
    # ==========================================

    guest_document_limit: int = Field(default=2, ge=1)
    guest_max_file_size_mb: int = Field(default=65, ge=1)
    guest_request_limit: int = Field(default=15, ge=1)

    guest_inactivity_minutes: int = Field(default=60, ge=1)

    guest_session_max_hours: int = Field(default=24, ge=1)

    # ==========================================
    # Registered User Configuration
    # ==========================================

    registered_document_limit: int = Field(default=20, ge=1)

    registered_max_file_size_mb: int = Field(default=65, ge=1)

    registered_request_limit: int = Field(default=100, ge=1)

    registered_session_days: int = Field(default=7, ge=1)

    # ==========================================
    # Rate Limiting
    # ==========================================

    rate_limit_window_minutes: int = Field(default=60, ge=1)

    max_concurrent_requests_per_user: int = Field(default=1, ge=1)

    # ==========================================
    # Multilingual Document Processing
    # ==========================================

    multilingual_enabled: bool = True
    language_detection_enabled: bool = True
    ocr_enabled: bool = True

    ocr_default_language: str = "eng"

    ocr_dpi: int = Field(
        default=300,
        ge=72,
        le=600,
    )

    ocr_timeout_seconds: int = Field(
        default=60,
        ge=1,
    )

    ocr_confidence_threshold: float = Field(
        default=75.0,
        ge=0,
        le=100
    )

    ocr_advanced_processing_enabled: bool = True

    ocr_max_advanced_attempts: int = Field(
        default=3,
        ge=1,
        le=5
    )

    ocr_secondary_engine_enabled: bool = True

    ocr_paddle_language: str = "en"

    ocr_paddle_cpu_threads: int = Field(
        default=4,
        ge=1,
        le=10
    )

    ocr_paddle_recognition_batch_size: int = Field(
        default=8,
        ge=1,
        le=32
    )

    ocr_paddle_detection_limit: int = Field(
        default=2048,
        ge=640,
        le=4096
    )

    #Gemma Model
    gemma_model_context: int = Field(default=8786)

    #Retrival
    top_k_retrival: int = Field(default=25, ge=1, le=100)
    # Qdrant configuration

    qdrant_host: str = "127.0.0.1"
    qdrant_port: int = Field(default=6333, ge=1, le=65535)
    qdrant_grpc_port: int = Field(default=6334, ge=1, le=65535)
    qdrant_prefer_grpc: bool = False
    qdrant_timeout_seconds: int = Field(default=30, gt=0)

    qdrant_public_collection: str = "arags_public"
    qdrant_private_collection: str = "arags_private"
    qdrant_guest_collection: str = "arags_guest"

    # Ollama configuration

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_timeout_seconds: int = Field(default=120, gt=0)

    llm_model: str = "qwen2.5:3b"
    embedding_model: str = "nomic-embed-text:latest"


    # Chunking Configuration

    chunk_min_tokens: int = Field(default=128, ge=1)

    chunk_target_tokens: int = Field(default=384, ge=1)

    chunk_max_tokens: int = Field(default=512, ge=1)

    chunk_semantic_threshold: float = Field(
        default=0.65,
        ge=-1.0,
        le=1.0,
    )

    # Redis Configuration

    redis_host: str = "127.0.0.1"
    redis_port: int = 6379
    redis_db: int = 0
    redis_max_connections: int = 20
    redis_socket_timeout: int = 5
    redis_connect_timeout: int = 5

    # Guest Session Configuration

    session_inactivity_seconds: int = 1800
    session_cleanup_interval_seconds: int = 30

    # Embedding Configuration

    embedding_dimensions: int = Field(
        default=768,
        gt=0,
    )

    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=128,
    )

    embedding_tokenizer: str = (
        "nomic-ai/nomic-embed-text-v1.5"
    )

    # ==========================================
    # Storage Configuration
    # ==========================================

    storage_path: Path = Path("storage")

    # ==========================================
    # Logger
    # ==========================================

    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL"
    ] = "INFO"

    # ==========================================
    # Derived Configuration Properties
    # ==========================================

    @property
    def guest_max_file_size_bytes(self) -> int:
        return self.guest_max_file_size_mb * 1024 * 1024

    @property
    def registered_max_file_size_bytes(self) -> int:
        return self.registered_max_file_size_mb * 1024 * 1024

    @property
    def rate_limit_window_seconds(self) -> int:
        return self.rate_limit_window_minutes * 60

    @property
    def absolute_storage_path(self) -> Path:
        return (PROJECT_ROOT / self.storage_path).resolve()

    # ==========================================
    # Cross-field Validation
    # ==========================================

    @model_validator(mode="after")
    def validate_configuration(self) -> "Settings":

        if self.app_env == "production" and self.debug:
            raise ValueError("Debug mode must be disabled in production.")

        if self.guest_document_limit > self.registered_document_limit:
            raise ValueError(
                "Guest document limit cannot exceed registered document limit."
            )

        if self.guest_max_file_size_mb > self.registered_max_file_size_mb:
            raise ValueError(
                "Guest file size limit cannot exceed registered file size limit."
            )

        if self.guest_request_limit > self.registered_request_limit:
            raise ValueError(
                "Guest request limit cannot exceed registered request limit."
            )

        if self.guest_inactivity_minutes > self.guest_session_max_hours * 60:
            raise ValueError(
                "Guest inactivity timeout cannot exceed "
                "the maximum guest session lifetime."
            )

        if not self.supported_file_types:
            raise ValueError("At least one file type must be supported.")

        return self

    @model_validator(mode="after")
    def validate_chunking_configuration(self):

        if not (
            self.chunk_min_tokens
            <= self.chunk_target_tokens
            <= self.chunk_max_tokens
        ):
            raise ValueError(
                "Chunk sizes must satisfy: "
                "minimum <= target <= maximum"
            )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application configuration."""
    return Settings()


