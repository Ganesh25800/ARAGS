import logging

import structlog

from core.config import get_settings


settings = get_settings()


SENSITIVE_FIELDS = {
    "password",
    "password_hash",
    "secret",
    "api_key",
    "access_token",
    "refresh_token",
    "authorization",
    "cookie",
    "client_secret",
    "document_content",
    "user_query",
    "generated_answer",
}


def add_app_context(logger, method_name, event_dict):
    """Add application information to every log."""

    event_dict["app_name"] = settings.app_name
    event_dict["environment"] = settings.app_env

    return event_dict


def filter_sensitive_data(logger, method_name, event_dict):
    """Mask known sensitive fields in structured logs."""

    def redact(value):
        if isinstance(value, dict):
            return {
                key: (
                    "[REDACTED]"
                    if str(key).lower() in SENSITIVE_FIELDS
                    else redact(item)
                )
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [redact(item) for item in value]

        return value

    return redact(event_dict)


def configure_logging():
    """Configure the application's structured logging."""

    log_level = getattr(logging, settings.log_level)

    if settings.app_env == "development":
        renderer = structlog.dev.ConsoleRenderer()
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            add_app_context,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(
                fmt="iso",
                utc=True
            ),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            filter_sensitive_data,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            log_level
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )








if __name__ == "__main__":
    configure_logging()

    logger = structlog.get_logger()

    logger.debug("Debug message")
    logger.info("Application started")
    logger.warning("Warning message")
    logger.error("Error message")