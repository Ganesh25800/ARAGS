import pytest
from pydantic import ValidationError

from backend.core.config import PROJECT_ROOT, Settings, get_settings


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    """Prevent external configuration from affecting unit tests."""
    field_names = {name.lower() for name in Settings.model_fields}

    import os

    for key in list(os.environ):
        if key.lower() in field_names:
            monkeypatch.delenv(key, raising=False)

    get_settings.cache_clear()

    yield

    get_settings.cache_clear()


# Application configuration


def test_default_configuration():
    settings = Settings(_env_file=None)

    assert settings.app_name == "ARAGS"
    assert settings.app_version == "1.0.0"
    assert settings.app_env == "development"
    assert settings.port == 8000


# Document configuration


def test_supported_file_types():
    settings = Settings(_env_file=None)

    assert settings.supported_file_types == ("pdf", "txt")


def test_document_limits():
    settings = Settings(_env_file=None)

    assert settings.guest_document_limit == 2
    assert settings.registered_document_limit == 20
    assert settings.max_files_per_upload == 2
    assert settings.max_pdf_pages == 250


# Derived properties


def test_file_size_conversion():
    settings = Settings(_env_file=None)

    assert settings.guest_max_file_size_bytes == 10485760
    assert settings.registered_max_file_size_bytes == 20971520


def test_rate_limit_conversion():
    settings = Settings(_env_file=None)

    assert settings.rate_limit_window_seconds == 3600


def test_absolute_storage_path():
    settings = Settings(_env_file=None)

    assert settings.absolute_storage_path.is_absolute()
    assert settings.absolute_storage_path == PROJECT_ROOT / "storage"


# Multilingual configuration


def test_multilingual_configuration():
    settings = Settings(_env_file=None)

    assert settings.multilingual_enabled is True
    assert settings.language_detection_enabled is True
    assert settings.ocr_enabled is True
    assert settings.ocr_default_language == "eng"
    assert settings.ocr_dpi == 300


# Field validation


@pytest.mark.parametrize("port", [0, -1, 65536, 90000])
def test_invalid_port(port):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, port=port)


@pytest.mark.parametrize("port", [1, 8000, 65535])
def test_valid_port(port):
    settings = Settings(_env_file=None, port=port)

    assert settings.port == port


def test_unsupported_file_type():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            supported_file_types=("pdf", "docx"),
        )


def test_empty_file_types():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, supported_file_types=())


# Cross-field validation


def test_invalid_guest_document_limit():
    with pytest.raises(
        ValidationError,
        match="Guest document limit cannot exceed",
    ):
        Settings(
            _env_file=None,
            guest_document_limit=30,
            registered_document_limit=20,
        )


def test_invalid_guest_file_size():
    with pytest.raises(
        ValidationError,
        match="Guest file size limit cannot exceed",
    ):
        Settings(
            _env_file=None,
            guest_max_file_size_mb=30,
            registered_max_file_size_mb=20,
        )


def test_invalid_guest_request_limit():
    with pytest.raises(
        ValidationError,
        match="Guest request limit cannot exceed",
    ):
        Settings(
            _env_file=None,
            guest_request_limit=150,
            registered_request_limit=100,
        )


def test_invalid_guest_session_timeout():
    with pytest.raises(
        ValidationError,
        match="Guest inactivity timeout cannot exceed",
    ):
        Settings(
            _env_file=None,
            guest_inactivity_minutes=1500,
            guest_session_max_hours=24,
        )


def test_production_debug_validation():
    with pytest.raises(
        ValidationError,
        match="Debug mode must be disabled",
    ):
        Settings(
            _env_file=None,
            app_env="production",
            debug=True,
        )


# Environment variable loading


def test_environment_variable_override(monkeypatch):
    monkeypatch.setenv("PORT", "9000")

    settings = Settings(_env_file=None)

    assert settings.port == 9000


# Configuration immutability


def test_frozen_configuration():
    settings = Settings(_env_file=None)

    with pytest.raises(ValidationError):
        settings.port = 9000


# Configuration caching


def test_settings_cache(monkeypatch):
    monkeypatch.setenv("PORT", "8000")

    first = get_settings()
    second = get_settings()

    assert first is second


def test_cache_clear():
    first = get_settings()

    get_settings.cache_clear()

    second = get_settings()

    assert first is not second
