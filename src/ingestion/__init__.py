"""
Data ingestion module for Trade Pipeline.

Provides asynchronous market data capture from IBKR with efficient
database persistence using producer-consumer pattern.
"""

from __future__ import annotations

from src.ingestion.pipeline import MarketDataConsumer, MarketDataProducer

__all__ = ["MarketDataProducer", "MarketDataConsumer"]

