"""
Database module for Trade Pipeline.

Provides async PostgreSQL connectivity with TimescaleDB support
for high-performance time-series data storage.
"""

from __future__ import annotations

from src.database.db_manager import DatabaseManager
from src.database.models import MarketTick, TickSchema

__all__ = ["DatabaseManager", "MarketTick", "TickSchema"]

