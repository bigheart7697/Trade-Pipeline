"""
Trading engine module for the Trade Pipeline.

Provides the StrategyEngine which orchestrates market data processing,
signal generation, risk management, and order execution with integrated
circuit breaker protection.
"""

from __future__ import annotations

from src.engine.strategy_engine import StrategyEngine

__all__ = [
    "StrategyEngine",
]

