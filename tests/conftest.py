"""
Pytest configuration and shared fixtures.

All fixtures defined here are automatically available to all test modules.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

if TYPE_CHECKING:
    from src.config import Settings


@pytest.fixture
def mock_env_vars() -> Generator[dict[str, str], None, None]:
    """
    Provide mock environment variables for testing.

    Yields:
        Dictionary of mock environment variables.
    """
    env_vars: dict[str, str] = {
        "IBKR_HOST": "127.0.0.1",
        "IBKR_PORT": "7497",
        "IBKR_CLIENT_ID": "1",
        "IBKR_READONLY": "false",
        "IBKR_TIMEOUT": "20.0",
        "DB_HOST": "localhost",
        "DB_PORT": "5432",
        "DB_USER": "test_user",
        "DB_PASSWORD": "test_password",
        "DB_NAME": "test_trading",
        "DB_SSL_MODE": "disable",
        "LOG_LEVEL": "DEBUG",
        "TRADING_ENVIRONMENT": "development",
        "TRADING_ENABLE_TRADING": "false",
        "TRADING_PAPER_TRADING": "true",
        "DEBUG": "true",
    }
    with patch.dict("os.environ", env_vars, clear=False):
        yield env_vars


@pytest.fixture
def test_settings(mock_env_vars: dict[str, str]) -> Generator[Settings, None, None]:
    """
    Provide test settings instance with mock values.

    Args:
        mock_env_vars: Mock environment variables fixture.

    Yields:
        Settings instance configured for testing.
    """
    from src.config import Settings, clear_settings_cache

    clear_settings_cache()
    settings = Settings()
    yield settings
    clear_settings_cache()

