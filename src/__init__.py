"""
Trade Pipeline - High-Frequency Algorithmic Trading System.

A robust trading system with IBKR connectivity, PostgreSQL persistence,
and real-time analytics.

Supports two trading modes:
- LIVE: Real IBKR connection via ib_insync
- SHADOW: Mock broker for validation/testing with simulated slippage and latency

Abstract Interfaces:
- IStrategy: Base class for trading strategies
- IRiskManager: Base class for risk management
- IExecutionHandler: Base class for order execution
"""

from __future__ import annotations

from src.brokers import (
    BrokerConnection,
    IBKRConnection,
    MockIBKR,
    MockIBKRConnection,
    create_broker_connection,
)
from src.data import (
    CorporateAction,
    CorporateActionsMonitor,
    CorporateActionsSettings,
    CorporateActionType,
    NotificationSettings,
    check_upcoming_events,
)
from src.database import DatabaseManager, MarketTick, TickSchema
from src.execution import OrderExecutor, OrderState, OrderStatus, OrderTimeoutError
from src.ingestion import MarketDataConsumer, MarketDataProducer
from src.interfaces import (
    ExecutionResult,
    IExecutionHandler,
    IRiskManager,
    IStrategy,
    MarketTick as MarketTickEvent,
    OrderAction,
    OrderEvent,
    OrderType,
    RejectedSignal,
    RejectionReason,
    SignalDirection,
    SignalEvent,
)
from src.risk import Portfolio, RiskManager, RiskSettings

__version__ = "0.1.0"
__all__: list[str] = [
    "__version__",
    # Abstract Interfaces (ABCs)
    "IStrategy",
    "IRiskManager",
    "IExecutionHandler",
    # Event Types
    "SignalEvent",
    "SignalDirection",
    "OrderEvent",
    "OrderAction",
    "OrderType",
    "ExecutionResult",
    "RejectedSignal",
    "RejectionReason",
    "MarketTickEvent",
    # Broker connections
    "IBKRConnection",
    "MockIBKR",
    "MockIBKRConnection",
    "BrokerConnection",
    "create_broker_connection",
    # Corporate Actions / Data
    "CorporateAction",
    "CorporateActionsMonitor",
    "CorporateActionsSettings",
    "CorporateActionType",
    "NotificationSettings",
    "check_upcoming_events",
    # Database
    "DatabaseManager",
    "MarketTick",
    "TickSchema",
    # Ingestion
    "MarketDataProducer",
    "MarketDataConsumer",
    # Execution
    "OrderExecutor",
    "OrderState",
    "OrderStatus",
    "OrderTimeoutError",
    # Risk
    "Portfolio",
    "RiskManager",
    "RiskSettings",
]

