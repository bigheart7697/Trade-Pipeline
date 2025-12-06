"""
Logging configuration using Loguru.

Provides thread-safe, structured logging with file rotation and compression.
Includes secret redaction to prevent sensitive data exposure.
"""

from __future__ import annotations

import re
import sys
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from src.config import LoggingSettings


# Patterns for detecting and redacting sensitive information
SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Database DSN with password: postgresql://user:password@host
    (re.compile(r"(postgresql://[^:]+:)([^@]+)(@)"), r"\1***\3"),
    # Generic password patterns
    (re.compile(r"(password\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(passwd\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(pwd\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    # API keys and tokens
    (re.compile(r"(api_key\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(apikey\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(api-key\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(secret\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(secret_key\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(token\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(access_token\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(auth_token\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(bearer\s+)([^\s]+)", re.IGNORECASE), r"\1***"),
    # AWS credentials
    (re.compile(r"(aws_secret_access_key\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    (re.compile(r"(aws_access_key_id\s*[=:]\s*)['\"]?([^'\"\s,;}\]]+)['\"]?", re.IGNORECASE), r"\1***"),
    # Connection strings with credentials
    (re.compile(r"(://[^:]+:)([^@]+)(@[^\s]+)"), r"\1***\3"),
]


def redact_secrets(message: str) -> str:
    """
    Redact sensitive information from a log message.

    Args:
        message: The log message that may contain sensitive data.

    Returns:
        The message with sensitive patterns replaced by '***'.

    Example:
        >>> redact_secrets("password=secret123")
        'password=***'
        >>> redact_secrets("postgresql://user:mypass@localhost/db")
        'postgresql://user:***@localhost/db'
    """
    result = message
    for pattern, replacement in SECRET_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def secret_filter(record: dict) -> bool:
    """
    Loguru filter function that redacts secrets from log messages.

    This filter modifies the record in-place to redact sensitive information
    before the message is formatted and written.

    Args:
        record: The loguru log record dictionary.

    Returns:
        True to allow the message to be logged (after redaction).
    """
    # Redact the main message
    if "message" in record:
        record["message"] = redact_secrets(record["message"])

    # Redact extra fields that might contain secrets
    if "extra" in record and record["extra"]:
        for key, value in list(record["extra"].items()):
            if isinstance(value, str):
                record["extra"][key] = redact_secrets(value)

    return True


def setup_logging(settings: LoggingSettings | None = None) -> None:
    """
    Configure loguru logger with application settings.

    Args:
        settings: Logging settings. If None, loads from config.

    Example:
        >>> from src.logging_setup import setup_logging
        >>> setup_logging()
    """
    if settings is None:
        from src.config import get_settings

        settings = get_settings().logging

    # Remove default handler
    logger.remove()

    # Console handler with colored output and secret redaction
    logger.add(
        sys.stderr,
        format=settings.format,
        level=settings.level,
        colorize=True,
        backtrace=True,
        diagnose=True,
        filter=secret_filter,
    )

    # File handler with rotation, compression, and secret redaction
    log_file = settings.log_dir / "trade_pipeline_{time:YYYY-MM-DD}.log"
    logger.add(
        str(log_file),
        format=settings.format,
        level=settings.level,
        rotation=settings.rotation,
        retention=settings.retention,
        compression=settings.compression,
        serialize=settings.serialize,
        backtrace=True,
        diagnose=True,
        enqueue=True,  # Thread-safe async logging
        filter=secret_filter,
    )

    # Error-specific log file with secret redaction
    error_log_file = settings.log_dir / "errors_{time:YYYY-MM-DD}.log"
    logger.add(
        str(error_log_file),
        format=settings.format,
        level="ERROR",
        rotation=settings.rotation,
        retention=settings.retention,
        compression=settings.compression,
        serialize=True,  # JSON format for error analysis
        backtrace=True,
        diagnose=True,
        enqueue=True,
        filter=secret_filter,
    )

    logger.info("Logging configured successfully")


def get_logger(name: str) -> "logger":  # type: ignore[valid-type]
    """
    Get a contextualized logger instance.

    Args:
        name: Logger name/context (typically __name__).

    Returns:
        Configured logger instance with context.

    Example:
        >>> log = get_logger(__name__)
        >>> log.info("Processing started")
    """
    return logger.bind(name=name)

