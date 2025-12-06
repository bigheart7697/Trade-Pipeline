"""
Broker connectivity modules.

Provides robust connection wrappers for various brokers.

Supports two modes:
- LIVE: Real IBKR connection via ib_insync
- SHADOW: Mock broker for validation/testing with simulated slippage and latency
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.brokers.ib_connector import IBKRConnection
from src.brokers.mock_broker import MockIBKR, MockIBKRConnection

if TYPE_CHECKING:
    from src.config import IBKRSettings, TradingSettings

# Type alias for broker connection (either real or mock)
BrokerConnection = IBKRConnection | MockIBKRConnection


def create_broker_connection(
    ibkr_settings: "IBKRSettings",
    trading_settings: "TradingSettings",
    *,
    auto_reconnect: bool = True,
) -> BrokerConnection:
    """
    Factory function to create the appropriate broker connection.

    Creates either a real IBKRConnection or MockIBKRConnection based on
    the TRADING_MODE setting.

    Args:
        ibkr_settings: IBKR connection settings.
        trading_settings: Trading settings including mode.
        auto_reconnect: Enable auto-reconnect (real broker only).

    Returns:
        IBKRConnection for LIVE mode, MockIBKRConnection for SHADOW mode.

    Example:
        >>> settings = get_settings()
        >>> broker = create_broker_connection(
        ...     settings.ibkr,
        ...     settings.trading,
        ... )
        >>> await broker.connect()
    """
    from loguru import logger

    if trading_settings.mode == "SHADOW":
        logger.warning(
            "Creating MockIBKRConnection (SHADOW mode)",
            slippage_bps=trading_settings.mock_slippage_bps,
            latency_seconds=trading_settings.mock_latency_seconds,
        )
        return MockIBKRConnection(
            settings=ibkr_settings,
            auto_reconnect=auto_reconnect,
            slippage_bps=trading_settings.mock_slippage_bps,
            latency_seconds=trading_settings.mock_latency_seconds,
        )
    else:
        logger.info("Creating IBKRConnection (LIVE mode)")
        return IBKRConnection(
            settings=ibkr_settings,
            auto_reconnect=auto_reconnect,
        )


__all__ = [
    "IBKRConnection",
    "MockIBKR",
    "MockIBKRConnection",
    "BrokerConnection",
    "create_broker_connection",
]

