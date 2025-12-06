"""
Mean Reversion Trading Strategy.

This strategy implements a statistical mean reversion approach using
Bollinger Bands-style entry and exit thresholds. It assumes that prices
tend to revert to their historical mean.

Entry Logic:
    - BUY when price falls below lower band (mean - std_dev * std)
    - SELL (short) when price rises above upper band (mean + std_dev * std)

Exit Logic:
    - Close LONG when price reverts to mean
    - Close SHORT when price reverts to mean
"""

from __future__ import annotations

import statistics
from collections import deque
from datetime import datetime, timezone
from enum import Enum, auto
from typing import TYPE_CHECKING

from src.interfaces import (
    ExecutionResult,
    IStrategy,
    MarketTick,
    RejectedSignal,
    SignalDirection,
    SignalEvent,
)

if TYPE_CHECKING:
    pass


class PositionState(Enum):
    """Current position state for the strategy."""

    FLAT = auto()  # No position
    LONG = auto()  # Holding a long position
    SHORT = auto()  # Holding a short position


class MeanReversionStrategy(IStrategy):
    """
    Mean reversion strategy using statistical bands.

    Uses a rolling window of prices to calculate mean and standard deviation,
    then generates signals when price deviates significantly from the mean.

    Parameters:
        symbol: Trading symbol to trade.
        window: Lookback period for mean/std calculation (default: 20).
        std_dev: Number of standard deviations for entry threshold (default: 2.0).
        exit_std_dev: Number of standard deviations for exit threshold (default: 0.5).
        strategy_id: Optional custom strategy identifier.

    Example:
        >>> strategy = MeanReversionStrategy(symbol="AAPL", window=20, std_dev=2.0)
        >>> signal = strategy.calculate_signals(tick)
    """

    def __init__(
        self,
        symbol: str,
        window: int = 20,
        std_dev: float = 2.0,
        exit_std_dev: float = 0.5,
        strategy_id: str | None = None,
    ) -> None:
        """
        Initialize the mean reversion strategy.

        Args:
            symbol: Trading symbol to trade.
            window: Lookback period for calculations.
            std_dev: Entry threshold in standard deviations.
            exit_std_dev: Exit threshold in standard deviations.
            strategy_id: Optional custom identifier.
        """
        self._symbol = symbol
        self._window = window
        self._std_dev = std_dev
        self._exit_std_dev = exit_std_dev
        self._id = strategy_id or f"mean_reversion_{symbol}_{window}"

        # Price history using deque with maxlen to limit memory usage
        self._prices: deque[float] = deque(maxlen=window)

        # Current position state
        self._position: PositionState = PositionState.FLAT

        # Cache for latest calculations (for debugging)
        self._last_mean: float | None = None
        self._last_std: float | None = None
        self._last_price: float | None = None

    @property
    def strategy_id(self) -> str:
        """Unique identifier for this strategy instance."""
        return self._id

    @property
    def position(self) -> PositionState:
        """Current position state."""
        return self._position

    @property
    def is_warmed_up(self) -> bool:
        """Check if the strategy has enough data to generate signals."""
        return len(self._prices) >= self._window

    def _calculate_z_score(self, price: float, mean: float, std: float) -> float:
        """
        Calculate Z-score for the current price.

        Args:
            price: Current price.
            mean: Rolling mean.
            std: Rolling standard deviation.

        Returns:
            Z-score (number of standard deviations from mean).
        """
        if std == 0:
            return 0.0
        return (price - mean) / std

    def calculate_signals(self, tick: MarketTick) -> list[SignalEvent]:
        """
        Calculate trading signals from market tick data.

        On every tick:
        1. Append price to the rolling window
        2. If not warmed up, return empty (no signal)
        3. Calculate mean and std
        4. Generate entry/exit signals based on band breaches

        Args:
            tick: Market tick data to process.

        Returns:
            List containing a SignalEvent if a signal is generated,
            empty list otherwise (including during warmup).
        """
        # Only process ticks for our symbol
        if tick.symbol != self._symbol:
            return []

        price = tick.price

        # Append price to rolling window
        self._prices.append(price)
        self._last_price = price

        # Warming up - not enough data yet
        if not self.is_warmed_up:
            return []

        # Calculate statistics
        prices_list = list(self._prices)
        mean = statistics.mean(prices_list)
        std = statistics.stdev(prices_list)

        # Cache for debugging
        self._last_mean = mean
        self._last_std = std

        # Handle edge case of zero standard deviation
        if std == 0:
            return []

        # Calculate bands
        upper_band = mean + (std * self._std_dev)
        lower_band = mean - (std * self._std_dev)

        # Signal generation
        signal: SignalEvent | None = None

        # Entry signals (only when flat)
        if self._position == PositionState.FLAT:
            if price < lower_band:
                # Price below lower band - BUY signal
                signal = SignalEvent(
                    symbol=self._symbol,
                    direction=SignalDirection.LONG,
                    timestamp=tick.timestamp,
                    strategy_id=self._id,
                    strength=min(1.0, abs(self._calculate_z_score(price, mean, std)) / self._std_dev),
                    metadata={
                        "mean": mean,
                        "std": std,
                        "upper_band": upper_band,
                        "lower_band": lower_band,
                        "z_score": self._calculate_z_score(price, mean, std),
                    },
                )
            elif price > upper_band:
                # Price above upper band - SELL (short) signal
                signal = SignalEvent(
                    symbol=self._symbol,
                    direction=SignalDirection.SHORT,
                    timestamp=tick.timestamp,
                    strategy_id=self._id,
                    strength=min(1.0, abs(self._calculate_z_score(price, mean, std)) / self._std_dev),
                    metadata={
                        "mean": mean,
                        "std": std,
                        "upper_band": upper_band,
                        "lower_band": lower_band,
                        "z_score": self._calculate_z_score(price, mean, std),
                    },
                )

        # Exit signals (when holding a position)
        elif self._position == PositionState.LONG:
            # Exit long when price reverts to mean (or above)
            if price >= mean:
                signal = SignalEvent(
                    symbol=self._symbol,
                    direction=SignalDirection.FLAT,
                    timestamp=tick.timestamp,
                    strategy_id=self._id,
                    strength=1.0,
                    metadata={
                        "exit_reason": "mean_reversion",
                        "mean": mean,
                        "z_score": self._calculate_z_score(price, mean, std),
                    },
                )

        elif self._position == PositionState.SHORT:
            # Exit short when price reverts to mean (or below)
            if price <= mean:
                signal = SignalEvent(
                    symbol=self._symbol,
                    direction=SignalDirection.FLAT,
                    timestamp=tick.timestamp,
                    strategy_id=self._id,
                    strength=1.0,
                    metadata={
                        "exit_reason": "mean_reversion",
                        "mean": mean,
                        "z_score": self._calculate_z_score(price, mean, std),
                    },
                )

        return [signal] if signal else []

    async def on_tick(self, tick: MarketTick) -> list[SignalEvent]:
        """
        Async handler for incoming market ticks.

        Delegates to calculate_signals for the actual computation.

        Args:
            tick: Market tick data.

        Returns:
            List of SignalEvent objects generated from this tick.
        """
        return self.calculate_signals(tick)

    def on_order_filled(self, result: ExecutionResult) -> None:
        """
        Update position state when an order is filled.

        Args:
            result: The execution result.
        """
        if not result.success:
            return

        if result.symbol != self._symbol:
            return

        # Update position state based on the fill
        from src.interfaces import OrderAction

        if result.action == OrderAction.BUY:
            if self._position == PositionState.SHORT:
                # Covering a short position
                self._position = PositionState.FLAT
            else:
                # Opening a long position
                self._position = PositionState.LONG
        elif result.action == OrderAction.SELL:
            if self._position == PositionState.LONG:
                # Closing a long position
                self._position = PositionState.FLAT
            else:
                # Opening a short position
                self._position = PositionState.SHORT

    def on_order_rejected(self, rejected: RejectedSignal) -> None:
        """
        Handle rejected signals.

        Args:
            rejected: The rejected signal with reason.
        """
        # Position state doesn't change on rejection
        pass

    def reset(self) -> None:
        """Reset strategy state for backtesting or reinitialization."""
        self._prices.clear()
        self._position = PositionState.FLAT
        self._last_mean = None
        self._last_std = None
        self._last_price = None

    def __repr__(self) -> str:
        """
        Return a string representation with current Z-Score for debugging.

        Returns:
            String with strategy parameters and current state.
        """
        z_score_str = "N/A"
        if (
            self._last_price is not None
            and self._last_mean is not None
            and self._last_std is not None
            and self._last_std > 0
        ):
            z_score = self._calculate_z_score(
                self._last_price, self._last_mean, self._last_std
            )
            z_score_str = f"{z_score:.4f}"

        warmup_status = "Ready" if self.is_warmed_up else f"Warming ({len(self._prices)}/{self._window})"

        return (
            f"MeanReversionStrategy("
            f"symbol={self._symbol!r}, "
            f"window={self._window}, "
            f"std_dev={self._std_dev}, "
            f"exit_std_dev={self._exit_std_dev}, "
            f"position={self._position.name}, "
            f"z_score={z_score_str}, "
            f"status={warmup_status})"
        )


# Alias for Bollinger Bands-style mean reversion strategy
BollingerReversionStrategy = MeanReversionStrategy
