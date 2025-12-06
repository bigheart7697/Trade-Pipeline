"""
Configuration management using pydantic-settings.

Loads all secrets and configuration from environment variables / .env file.
Strictly typed and validated at startup.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, PostgresDsn, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class IBKRSettings(BaseSettings):
    """Interactive Brokers connection settings."""

    model_config = SettingsConfigDict(
        env_prefix="IBKR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = Field(
        default="127.0.0.1",
        description="TWS/Gateway host address",
    )
    port: int = Field(
        default=7497,
        ge=1,
        le=65535,
        description="TWS port (7497 paper, 7496 live) or Gateway (4002 paper, 4001 live)",
    )
    client_id: int = Field(
        default=1,
        ge=0,
        description="Unique client ID for this connection",
    )
    account: str = Field(
        default="",
        description="IBKR account ID (leave empty for default)",
    )
    readonly: bool = Field(
        default=False,
        description="Read-only connection mode",
    )
    timeout: float = Field(
        default=20.0,
        gt=0,
        description="Connection timeout in seconds",
    )

    @field_validator("port")
    @classmethod
    def validate_port(cls, v: int) -> int:
        """Validate port is within valid range."""
        if v < 1 or v > 65535:
            raise ValueError("Port must be between 1 and 65535")
        return v


class DatabaseSettings(BaseSettings):
    """PostgreSQL database connection settings."""

    model_config = SettingsConfigDict(
        env_prefix="DB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = Field(
        default="localhost",
        description="PostgreSQL host",
    )
    port: int = Field(
        default=5432,
        ge=1,
        le=65535,
        description="PostgreSQL port",
    )
    user: str = Field(
        default="postgres",
        description="Database username",
    )
    password: SecretStr = Field(
        default=SecretStr(""),
        description="Database password",
    )
    name: str = Field(
        default="trading",
        description="Database name",
    )
    min_pool_size: int = Field(
        default=5,
        ge=1,
        description="Minimum connection pool size",
    )
    max_pool_size: int = Field(
        default=20,
        ge=1,
        description="Maximum connection pool size",
    )
    ssl_mode: Literal["disable", "prefer", "require", "verify-ca", "verify-full"] = Field(
        default="prefer",
        description="SSL mode for database connection",
    )

    @property
    def dsn(self) -> str:
        """Construct PostgreSQL DSN from components."""
        password = self.password.get_secret_value()
        return (
            f"postgresql://{self.user}:{password}@{self.host}:{self.port}/{self.name}"
            f"?sslmode={self.ssl_mode}"
        )

    @property
    def async_dsn(self) -> str:
        """Construct async PostgreSQL DSN for asyncpg."""
        password = self.password.get_secret_value()
        return f"postgresql://{self.user}:{password}@{self.host}:{self.port}/{self.name}"

    @property
    def dsn_safe(self) -> str:
        """
        Construct PostgreSQL DSN with password masked for safe logging.

        Returns:
            DSN string with password replaced by '***'.
        """
        return (
            f"postgresql://{self.user}:***@{self.host}:{self.port}/{self.name}"
            f"?sslmode={self.ssl_mode}"
        )

    @property
    def async_dsn_safe(self) -> str:
        """
        Construct async PostgreSQL DSN with password masked for safe logging.

        Returns:
            DSN string with password replaced by '***'.
        """
        return f"postgresql://{self.user}:***@{self.host}:{self.port}/{self.name}"


class LoggingSettings(BaseSettings):
    """Logging configuration settings."""

    model_config = SettingsConfigDict(
        env_prefix="LOG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    level: Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Minimum log level",
    )
    format: str = Field(
        default="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {name}:{function}:{line} | {message}",
        description="Log message format",
    )
    rotation: str = Field(
        default="100 MB",
        description="Log file rotation size or time",
    )
    retention: str = Field(
        default="30 days",
        description="Log retention period",
    )
    compression: str = Field(
        default="gz",
        description="Log compression format",
    )
    serialize: bool = Field(
        default=False,
        description="Serialize logs as JSON",
    )

    @property
    def log_dir(self) -> Path:
        """Return the logs directory path."""
        log_path = Path("logs")
        log_path.mkdir(exist_ok=True)
        return log_path


class TradingSettings(BaseSettings):
    """Trading-specific configuration."""

    model_config = SettingsConfigDict(
        env_prefix="TRADING_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "staging", "production"] = Field(
        default="development",
        description="Trading environment",
    )
    mode: Literal["LIVE", "SHADOW"] = Field(
        default="LIVE",
        description="Trading mode: LIVE (real IBKR) or SHADOW (mock broker for validation)",
    )
    max_position_size: float = Field(
        default=10000.0,
        gt=0,
        description="Maximum position size in USD",
    )
    max_daily_loss: float = Field(
        default=1000.0,
        gt=0,
        description="Maximum daily loss limit in USD",
    )
    enable_trading: bool = Field(
        default=False,
        description="Enable live trading (safety flag)",
    )
    paper_trading: bool = Field(
        default=True,
        description="Use paper trading account",
    )
    # Mock broker settings (only used when mode=SHADOW)
    mock_slippage_bps: float = Field(
        default=1.0,
        ge=0,
        description="Mock broker slippage in basis points (1 bp = 0.0001)",
    )
    mock_latency_seconds: float = Field(
        default=0.2,
        gt=0,
        description="Mock broker simulated execution latency in seconds",
    )


class StrategySettings(BaseSettings):
    """Strategy-specific configuration for BollingerReversionStrategy."""

    model_config = SettingsConfigDict(
        env_prefix="STRATEGY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    window: int = Field(
        default=20,
        ge=2,
        description="Lookback period for mean/std calculation (Bollinger Bands window)",
    )
    std_dev: float = Field(
        default=2.0,
        gt=0,
        description="Number of standard deviations for entry threshold (Bollinger Bands width)",
    )
    exit_std_dev: float = Field(
        default=0.5,
        ge=0,
        description="Number of standard deviations for exit threshold",
    )


class HealthSettings(BaseSettings):
    """Health check endpoint configuration."""

    model_config = SettingsConfigDict(
        env_prefix="HEALTH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enabled: bool = Field(
        default=True,
        description="Enable health check HTTP endpoint",
    )
    host: str = Field(
        default="0.0.0.0",
        description="Host address to bind health check server",
    )
    port: int = Field(
        default=8080,
        ge=1,
        le=65535,
        description="Port for health check HTTP endpoint",
    )
    path: str = Field(
        default="/health",
        description="URL path for the health check endpoint",
    )


class MetricsSettings(BaseSettings):
    """Prometheus metrics export configuration."""

    model_config = SettingsConfigDict(
        env_prefix="METRICS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enabled: bool = Field(
        default=True,
        description="Enable Prometheus metrics export",
    )
    port: int = Field(
        default=9090,
        ge=1,
        le=65535,
        description="Port for Prometheus metrics HTTP endpoint",
    )


class Settings(BaseSettings):
    """
    Root settings class aggregating all configuration sections.

    Usage:
        from src.config import get_settings
        settings = get_settings()
        print(settings.ibkr.host)
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Nested settings
    ibkr: IBKRSettings = Field(default_factory=IBKRSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    trading: TradingSettings = Field(default_factory=TradingSettings)
    strategy: StrategySettings = Field(default_factory=StrategySettings)
    health: HealthSettings = Field(default_factory=HealthSettings)
    metrics: MetricsSettings = Field(default_factory=MetricsSettings)

    # Application-level settings
    app_name: str = Field(
        default="trade-pipeline",
        description="Application name",
    )
    debug: bool = Field(
        default=False,
        description="Enable debug mode",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Get cached application settings.

    Returns singleton instance for performance.
    Settings are loaded from .env file and environment variables.

    Returns:
        Settings: The application settings instance.

    Example:
        >>> settings = get_settings()
        >>> settings.ibkr.port
        7497
    """
    return Settings()


def clear_settings_cache() -> None:
    """
    Clear the settings cache.

    Useful for testing or reloading configuration.
    """
    get_settings.cache_clear()

