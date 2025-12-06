"""
Backtesting module for historical data replay and strategy validation.

Provides:
- BacktestEngine: IBKRConnection-compatible interface that reads from TimescaleDB
- Tick-by-tick historical data replay with simulated time
- Latency simulation for realistic order fill behavior
- Performance metrics: trades, max drawdown, Sharpe ratio
"""

from src.backtest.engine import (
    BacktestConfig,
    BacktestContract,
    BacktestEngine,
    BacktestOrder,
    BacktestResults,
    BacktestTicker,
    BacktestTrade,
    SimulatedTick,
    TradeRecord,
)

__all__ = [
    "BacktestConfig",
    "BacktestContract",
    "BacktestEngine",
    "BacktestOrder",
    "BacktestResults",
    "BacktestTicker",
    "BacktestTrade",
    "SimulatedTick",
    "TradeRecord",
]

