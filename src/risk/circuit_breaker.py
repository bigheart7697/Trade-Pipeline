"""
Flash Crash Circuit Breaker for the Trading Pipeline.

Provides:
- Rolling price history tracking per symbol
- Flash crash detection based on configurable thresholds
- Circuit breaker activation with cooldown period
- Manual reset requirement for safety

The circuit breaker triggers when price drops exceed a threshold
percentage within a specified lookback window. Once triggered,
it requires manual reset (human intervention) to resume trading.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from loguru import logger

from src.metrics import get_metrics

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass
class CircuitBreakerConfig:
    """
    Configuration for circuit breaker thresholds.

    Attributes:
        price_drop_threshold_pct: Trigger if price drops more than this percentage
            in the lookback window. Default: 5.0%.
        lookback_window_seconds: Time window to measure price drop in seconds.
            Default: 1.0 second.
        cooldown_seconds: Time before circuit breaker can be manually reset.
            Default: 300.0 seconds (5 minutes).
        max_response_time_ms: Maximum time allowed to trigger emergency stop
            after detection. Default: 500.0 ms.
    """

    price_drop_threshold_pct: float = 5.0
    lookback_window_seconds: float = 1.0
    cooldown_seconds: float = 300.0
    max_response_time_ms: float = 500.0


@dataclass
class PriceObservation:
    """A single price observation with timestamp."""

    timestamp: datetime
    price: float


@dataclass
class SymbolPriceHistory:
    """
    Rolling price history for a single symbol.

    Uses a deque for efficient append/pop operations while maintaining
    only prices within the lookback window.

    Attributes:
        symbol: The trading symbol being tracked.
        lookback_seconds: Time window for price history.
        observations: Deque of price observations.
    """

    symbol: str
    lookback_seconds: float = 1.0
    observations: deque[PriceObservation] = field(
        default_factory=lambda: deque(maxlen=10000)
    )

    def add_price(self, timestamp: datetime, price: float) -> None:
        """
        Add a price observation and prune old observations.

        Args:
            timestamp: Time of the price observation.
            price: The observed price.
        """
        self.observations.append(PriceObservation(timestamp=timestamp, price=price))
        self._prune_old_observations(timestamp)

    def _prune_old_observations(self, current_time: datetime) -> None:
        """Remove observations outside the lookback window."""
        cutoff_timestamp = current_time.timestamp() - self.lookback_seconds

        while (
            self.observations
            and self.observations[0].timestamp.timestamp() < cutoff_timestamp
        ):
            self.observations.popleft()

    def get_max_drop_percentage(self) -> float:
        """
        Calculate the maximum price drop percentage within the window.

        Returns:
            The percentage drop from the maximum price to the current price.
            Returns 0.0 if insufficient data.
        """
        if len(self.observations) < 2:
            return 0.0

        max_price = max(obs.price for obs in self.observations)
        current_price = self.observations[-1].price

        if max_price <= 0:
            return 0.0

        return ((max_price - current_price) / max_price) * 100


class CircuitBreaker:
    """
    Flash crash circuit breaker with rolling price history tracking.

    Monitors price movements for each symbol and triggers when a rapid
    price drop is detected. Once triggered, the circuit breaker blocks
    all trading until manually reset.

    The circuit breaker is designed to:
    1. Detect flash crash conditions (rapid price drops)
    2. Trigger emergency stop within 500ms of detection
    3. Require manual reset for safety (no automatic recovery)

    Example:
        >>> config = CircuitBreakerConfig(price_drop_threshold_pct=5.0)
        >>> breaker = CircuitBreaker(config)
        >>>
        >>> # Check each price tick
        >>> triggered = breaker.check_price("SPY", 100.0, timestamp1)
        >>> triggered = breaker.check_price("SPY", 94.0, timestamp2)  # -6% drop
        >>> assert triggered is True
        >>> assert breaker.is_active is True
        >>>
        >>> # Manual reset required
        >>> breaker.reset()
        >>> assert breaker.is_active is False

    Attributes:
        config: Circuit breaker configuration.
    """

    def __init__(
        self,
        config: CircuitBreakerConfig | None = None,
        *,
        on_triggered: Callable[[str, float], None] | None = None,
    ) -> None:
        """
        Initialize the circuit breaker.

        Args:
            config: Configuration for thresholds. Uses defaults if None.
            on_triggered: Optional callback when circuit breaker fires.
                Called with (symbol, drop_percentage).
        """
        self._config = config or CircuitBreakerConfig()
        self._on_triggered = on_triggered

        # Price history per symbol
        self._price_history: dict[str, SymbolPriceHistory] = {}

        # Circuit breaker state
        self._active = False
        self._triggered_at: datetime | None = None
        self._trigger_symbol: str | None = None
        self._trigger_drop_pct: float | None = None

        logger.info(
            "CircuitBreaker initialized",
            price_drop_threshold_pct=self._config.price_drop_threshold_pct,
            lookback_window_seconds=self._config.lookback_window_seconds,
            cooldown_seconds=self._config.cooldown_seconds,
        )

    @property
    def config(self) -> CircuitBreakerConfig:
        """Get the circuit breaker configuration."""
        return self._config

    @property
    def is_active(self) -> bool:
        """Check if circuit breaker is currently active (triggered)."""
        return self._active

    @property
    def triggered_at(self) -> datetime | None:
        """Get the timestamp when circuit breaker was triggered."""
        return self._triggered_at

    @property
    def trigger_symbol(self) -> str | None:
        """Get the symbol that triggered the circuit breaker."""
        return self._trigger_symbol

    @property
    def trigger_drop_pct(self) -> float | None:
        """Get the drop percentage that triggered the circuit breaker."""
        return self._trigger_drop_pct

    def check_price(
        self,
        symbol: str,
        price: float,
        timestamp: datetime,
    ) -> bool:
        """
        Check a price update and determine if circuit breaker should trigger.

        Adds the price to the symbol's rolling history and checks if the
        price drop exceeds the configured threshold.

        Args:
            symbol: Trading symbol.
            price: Current price.
            timestamp: Timestamp of the price observation.

        Returns:
            True if the circuit breaker was triggered by this price update,
            False otherwise.

        Note:
            Once triggered, subsequent calls return False but the circuit
            breaker remains active until manually reset.
        """
        # If already active, just track price but don't re-trigger
        if self._active:
            self._update_price_history(symbol, price, timestamp)
            return False

        # Update price history
        self._update_price_history(symbol, price, timestamp)

        # Check for flash crash condition
        history = self._price_history[symbol]
        drop_pct = history.get_max_drop_percentage()

        if drop_pct >= self._config.price_drop_threshold_pct:
            self._trigger(symbol, drop_pct, timestamp)
            return True

        return False

    def _update_price_history(
        self,
        symbol: str,
        price: float,
        timestamp: datetime,
    ) -> None:
        """Update price history for a symbol."""
        if symbol not in self._price_history:
            self._price_history[symbol] = SymbolPriceHistory(
                symbol=symbol,
                lookback_seconds=self._config.lookback_window_seconds,
            )

        self._price_history[symbol].add_price(timestamp, price)

    def _trigger(self, symbol: str, drop_pct: float, timestamp: datetime) -> None:
        """Trigger the circuit breaker."""
        self._active = True
        self._triggered_at = timestamp
        self._trigger_symbol = symbol
        self._trigger_drop_pct = drop_pct

        # Log critical alert
        logger.critical(
            "CIRCUIT BREAKER TRIGGERED",
            symbol=symbol,
            drop_percentage=round(drop_pct, 2),
            threshold_pct=self._config.price_drop_threshold_pct,
            timestamp=timestamp.isoformat(),
        )

        # Track metric
        get_metrics().inc_circuit_breaker_triggered()

        # Execute callback if provided
        if self._on_triggered:
            self._on_triggered(symbol, drop_pct)

    def reset(self) -> bool:
        """
        Reset the circuit breaker (requires human intervention).

        The circuit breaker can only be reset after the cooldown period
        has elapsed since triggering. This ensures a minimum pause in
        trading after a flash crash event.

        Returns:
            True if the circuit breaker was successfully reset,
            False if the cooldown period has not elapsed.

        Raises:
            RuntimeError: If circuit breaker is not currently active.
        """
        if not self._active:
            logger.warning("Cannot reset circuit breaker - not currently active")
            return False

        # Check cooldown period
        if self._triggered_at is not None:
            elapsed = (
                datetime.now(timezone.utc) - self._triggered_at
            ).total_seconds()

            if elapsed < self._config.cooldown_seconds:
                remaining = self._config.cooldown_seconds - elapsed
                logger.warning(
                    "Cannot reset circuit breaker - cooldown period not elapsed",
                    elapsed_seconds=round(elapsed, 1),
                    cooldown_seconds=self._config.cooldown_seconds,
                    remaining_seconds=round(remaining, 1),
                )
                return False

        # Reset state
        previous_symbol = self._trigger_symbol
        previous_drop = self._trigger_drop_pct

        self._active = False
        self._triggered_at = None
        self._trigger_symbol = None
        self._trigger_drop_pct = None

        # Clear price history to avoid immediate re-trigger
        self._price_history.clear()

        logger.success(
            "CIRCUIT BREAKER RESET",
            previous_trigger_symbol=previous_symbol,
            previous_drop_pct=previous_drop,
        )

        return True

    def force_reset(self) -> None:
        """
        Force reset the circuit breaker, bypassing cooldown.

        WARNING: This should only be used in exceptional circumstances
        where the cooldown period must be bypassed. Use with caution.
        """
        if not self._active:
            return

        logger.warning(
            "CIRCUIT BREAKER FORCE RESET - bypassing cooldown",
            trigger_symbol=self._trigger_symbol,
            trigger_drop_pct=self._trigger_drop_pct,
        )

        self._active = False
        self._triggered_at = None
        self._trigger_symbol = None
        self._trigger_drop_pct = None
        self._price_history.clear()

    def get_symbol_drop_percentage(self, symbol: str) -> float:
        """
        Get the current drop percentage for a symbol.

        Args:
            symbol: Trading symbol to check.

        Returns:
            Current drop percentage, or 0.0 if no history.
        """
        if symbol not in self._price_history:
            return 0.0
        return self._price_history[symbol].get_max_drop_percentage()

    def get_status(self) -> dict[str, Any]:
        """
        Get comprehensive circuit breaker status.

        Returns:
            Dictionary with current state information.
        """
        return {
            "is_active": self._active,
            "triggered_at": self._triggered_at.isoformat() if self._triggered_at else None,
            "trigger_symbol": self._trigger_symbol,
            "trigger_drop_pct": self._trigger_drop_pct,
            "config": {
                "price_drop_threshold_pct": self._config.price_drop_threshold_pct,
                "lookback_window_seconds": self._config.lookback_window_seconds,
                "cooldown_seconds": self._config.cooldown_seconds,
            },
            "tracked_symbols": list(self._price_history.keys()),
        }

