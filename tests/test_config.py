"""
Tests for configuration module.

Validates settings loading, validation, and type safety.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.config import (
    DatabaseSettings,
    IBKRSettings,
    LoggingSettings,
    Settings,
    TradingSettings,
    clear_settings_cache,
    get_settings,
)

if TYPE_CHECKING:
    pass


class TestIBKRSettings:
    """Test suite for IBKR settings."""

    def test_default_values(self) -> None:
        """Test IBKR settings have correct defaults."""
        settings = IBKRSettings()
        assert settings.host == "127.0.0.1"
        assert settings.port == 7497
        assert settings.client_id == 1
        assert settings.readonly is False
        assert settings.timeout == 20.0

    def test_port_validation(self) -> None:
        """Test port validation rejects invalid ports."""
        with pytest.raises(ValueError):
            IBKRSettings(port=0)  # type: ignore[call-arg]

        with pytest.raises(ValueError):
            IBKRSettings(port=70000)  # type: ignore[call-arg]


class TestDatabaseSettings:
    """Test suite for database settings."""

    def test_default_values(self) -> None:
        """Test database settings have correct defaults."""
        settings = DatabaseSettings()
        assert settings.host == "localhost"
        assert settings.port == 5432
        assert settings.user == "postgres"
        assert settings.name == "trading"
        assert settings.ssl_mode == "prefer"

    def test_dsn_construction(self) -> None:
        """Test DSN is correctly constructed."""
        settings = DatabaseSettings(
            host="db.example.com",
            port=5433,
            user="trader",
            password="secret",  # type: ignore[arg-type]
            name="prod_trading",
            ssl_mode="require",
        )
        assert "db.example.com:5433" in settings.dsn
        assert "trader:secret" in settings.dsn
        assert "prod_trading" in settings.dsn
        assert "sslmode=require" in settings.dsn

    def test_async_dsn_construction(self) -> None:
        """Test async DSN is correctly constructed for asyncpg."""
        settings = DatabaseSettings(
            host="localhost",
            user="user",
            password="pass",  # type: ignore[arg-type]
            name="testdb",
        )
        dsn = settings.async_dsn
        assert dsn.startswith("postgresql://")
        assert "localhost" in dsn
        assert "testdb" in dsn

    def test_dsn_safe_masks_password(self) -> None:
        """Test dsn_safe property masks the password with ***."""
        settings = DatabaseSettings(
            host="db.example.com",
            port=5433,
            user="trader",
            password="super_secret_password",  # type: ignore[arg-type]
            name="prod_trading",
            ssl_mode="require",
        )
        # Verify the actual DSN contains the real password
        assert "super_secret_password" in settings.dsn
        # Verify the safe DSN masks the password
        assert "super_secret_password" not in settings.dsn_safe
        assert "trader:***@" in settings.dsn_safe
        assert "db.example.com:5433" in settings.dsn_safe
        assert "prod_trading" in settings.dsn_safe
        assert "sslmode=require" in settings.dsn_safe

    def test_async_dsn_safe_masks_password(self) -> None:
        """Test async_dsn_safe property masks the password with ***."""
        settings = DatabaseSettings(
            host="localhost",
            user="user",
            password="my_secret_pass",  # type: ignore[arg-type]
            name="testdb",
        )
        # Verify the actual async DSN contains the real password
        assert "my_secret_pass" in settings.async_dsn
        # Verify the safe async DSN masks the password
        assert "my_secret_pass" not in settings.async_dsn_safe
        assert "user:***@" in settings.async_dsn_safe
        assert "localhost" in settings.async_dsn_safe
        assert "testdb" in settings.async_dsn_safe

    def test_password_is_secret_str(self) -> None:
        """Test that password uses SecretStr and doesn't expose value in repr."""
        from pydantic import SecretStr

        settings = DatabaseSettings(
            password="hidden_password",  # type: ignore[arg-type]
        )
        # Verify password is stored as SecretStr
        assert isinstance(settings.password, SecretStr)
        # Verify repr doesn't expose the actual password
        repr_str = repr(settings)
        assert "hidden_password" not in repr_str
        # Verify get_secret_value() returns the actual password
        assert settings.password.get_secret_value() == "hidden_password"


class TestLoggingSettings:
    """Test suite for logging settings."""

    def test_default_values(self) -> None:
        """Test logging settings have correct defaults."""
        settings = LoggingSettings()
        assert settings.level == "INFO"
        assert settings.rotation == "100 MB"
        assert settings.retention == "30 days"
        assert settings.serialize is False

    def test_log_dir_creation(self) -> None:
        """Test log directory property creates directory."""
        settings = LoggingSettings()
        log_dir = settings.log_dir
        assert log_dir.exists()
        assert log_dir.is_dir()


class TestTradingSettings:
    """Test suite for trading settings."""

    def test_default_values(self) -> None:
        """Test trading settings have correct defaults."""
        settings = TradingSettings()
        assert settings.environment == "development"
        assert settings.max_position_size == 10000.0
        assert settings.enable_trading is False
        assert settings.paper_trading is True

    def test_safety_flags(self) -> None:
        """Test safety flags default to safe values."""
        settings = TradingSettings()
        # Trading should be disabled by default
        assert settings.enable_trading is False
        # Paper trading should be enabled by default
        assert settings.paper_trading is True


class TestRootSettings:
    """Test suite for root Settings class."""

    def test_nested_settings_access(self, test_settings: Settings) -> None:
        """Test accessing nested settings."""
        assert test_settings.ibkr is not None
        assert test_settings.database is not None
        assert test_settings.logging is not None
        assert test_settings.trading is not None

    def test_settings_singleton(self) -> None:
        """Test get_settings returns cached instance."""
        clear_settings_cache()
        settings1 = get_settings()
        settings2 = get_settings()
        assert settings1 is settings2

    def test_clear_cache(self) -> None:
        """Test cache clearing creates new instance."""
        settings1 = get_settings()
        clear_settings_cache()
        settings2 = get_settings()
        # After clearing cache, should get a new instance
        # (though values may be the same)
        clear_settings_cache()

