"""
Risk management module for the Trade Pipeline.

Provides pre-trade validation, kill switch functionality,
risk state persistence, and flash crash circuit breaker protection.
"""

from __future__ import annotations

from src.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from src.risk.risk_manager import Portfolio, RiskManager, RiskSettings

__all__ = [
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "Portfolio",
    "RiskManager",
    "RiskSettings",
]

