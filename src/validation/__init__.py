"""
Data validation module for Trade Pipeline.

Provides strict schema validation using pandera for market data
with statistical anomaly detection (fat finger protection).
"""

from __future__ import annotations

from src.validation.market_schema import (
    TickSchema,
    TickValidator,
    ValidationError,
)

__all__ = ["TickSchema", "TickValidator", "ValidationError"]

