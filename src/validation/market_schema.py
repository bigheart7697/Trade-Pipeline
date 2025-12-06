"""
Pandera schema definitions for market data validation.

Provides strict DataFrame-level validation with statistical anomaly detection
for market ticks. Designed to catch data quality issues before they propagate
through the trading pipeline.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pandas as pd
import pandera as pa
from pandera.typing import DateTime, Series

if TYPE_CHECKING:
    from collections.abc import Mapping


class ValidationError(Exception):
    """Raised when tick validation fails."""

    def __init__(self, message: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


class TickSchema(pa.DataFrameModel):
    """
    Pandera schema for validating market tick data.

    Validates individual ticks or batches of market data with:
    - Type enforcement (float, int, datetime)
    - Range constraints (price > 0, size >= 0)
    - Timezone awareness for timestamps (UTC)
    - Statistical anomaly detection (fat finger protection)

    Fields:
        price: Trade price as float, must be strictly positive.
        size: Trade size as int, must be non-negative.
        timestamp: Tick timestamp, must be timezone-aware (UTC).
        symbol: Trading symbol (optional for validation, used for grouping).
        exchange: Exchange identifier (optional).

    Example:
        >>> import pandas as pd
        >>> from datetime import datetime, timezone
        >>> df = pd.DataFrame({
        ...     'price': [150.25],
        ...     'size': [100],
        ...     'timestamp': [datetime.now(timezone.utc)],
        ...     'symbol': ['AAPL'],
        ...     'exchange': ['NASDAQ']
        ... })
        >>> validated = TickSchema.validate(df)
    """

    price: Series[float] = pa.Field(gt=0, description="Trade price, must be > 0")
    size: Series[int] = pa.Field(ge=0, description="Trade size, must be >= 0")
    timestamp: Series[DateTime] = pa.Field(description="Tick timestamp (UTC)")
    symbol: Series[str] = pa.Field(nullable=False, description="Trading symbol")
    exchange: Series[str] = pa.Field(nullable=True, description="Exchange identifier")

    class Config:
        """Pandera schema configuration."""

        strict = True
        coerce = True
        name = "TickSchema"
        ordered = False

    @pa.check("timestamp", name="timezone_aware")
    @classmethod
    def check_timezone_aware(cls, series: Series[DateTime]) -> Series[bool]:
        """
        Validate that all timestamps are timezone-aware (UTC).

        Args:
            series: Pandas series of timestamp values.

        Returns:
            Boolean series indicating which values pass validation.
        """

        def is_tz_aware(ts: datetime | pd.Timestamp) -> bool:
            if pd.isna(ts):
                return False
            if isinstance(ts, pd.Timestamp):
                return ts.tzinfo is not None
            return ts.tzinfo is not None

        return series.apply(is_tz_aware)


class TickValidator:
    """
    Stateful tick validator with rolling statistics for anomaly detection.

    Maintains a rolling window of recent prices per symbol to detect
    'fat finger' errors - ticks that deviate significantly from recent
    price history.

    The validator tracks the last N ticks per symbol and rejects any
    tick whose price deviates more than a configurable threshold from
    the rolling mean.

    Attributes:
        window_size: Number of ticks to use for rolling mean (default: 50).
        deviation_threshold: Maximum allowed deviation as fraction (default: 0.10 = 10%).

    Example:
        >>> validator = TickValidator(window_size=50, deviation_threshold=0.10)
        >>> tick_data = {
        ...     'price': 150.25,
        ...     'size': 100,
        ...     'timestamp': datetime.now(timezone.utc),
        ...     'symbol': 'AAPL',
        ...     'exchange': 'NASDAQ'
        ... }
        >>> try:
        ...     validated_df = validator.validate_tick(tick_data)
        ... except ValidationError as e:
        ...     print(f"Validation failed: {e}")
    """

    def __init__(
        self,
        window_size: int = 50,
        deviation_threshold: float = 0.10,
    ) -> None:
        """
        Initialize the tick validator.

        Args:
            window_size: Number of ticks for rolling mean calculation (default: 50).
            deviation_threshold: Maximum deviation from rolling mean as fraction
                                 (default: 0.10 for 10%).
        """
        self._window_size = window_size
        self._deviation_threshold = deviation_threshold
        # Track price history per symbol: symbol -> deque of prices
        self._price_history: dict[str, deque[float]] = {}

    @property
    def window_size(self) -> int:
        """Get the rolling window size."""
        return self._window_size

    @property
    def deviation_threshold(self) -> float:
        """Get the deviation threshold."""
        return self._deviation_threshold

    def get_price_history(self, symbol: str) -> list[float]:
        """
        Get the price history for a symbol.

        Args:
            symbol: Trading symbol.

        Returns:
            List of recent prices (copy).
        """
        if symbol not in self._price_history:
            return []
        return list(self._price_history[symbol])

    def clear_history(self, symbol: str | None = None) -> None:
        """
        Clear price history.

        Args:
            symbol: If provided, clear only that symbol's history.
                    If None, clear all history.
        """
        if symbol is None:
            self._price_history.clear()
        elif symbol in self._price_history:
            del self._price_history[symbol]

    def _check_fat_finger(self, symbol: str, price: float) -> tuple[bool, str | None]:
        """
        Check if a price represents a 'fat finger' error.

        A fat finger is detected when the price deviates more than
        the threshold from the rolling mean of recent prices.

        Args:
            symbol: Trading symbol.
            price: The price to check.

        Returns:
            Tuple of (is_valid, error_message).
            is_valid is True if price passes the check.
            error_message is None if valid, otherwise describes the issue.
        """
        if symbol not in self._price_history:
            # No history yet - accept the tick and start tracking
            return True, None

        history = self._price_history[symbol]
        if len(history) < self._window_size:
            # Not enough history - accept but don't apply strict check
            return True, None

        # Calculate rolling mean
        rolling_mean = sum(history) / len(history)

        # Calculate deviation
        if rolling_mean == 0:
            # Avoid division by zero - should not happen with price > 0
            return True, None

        deviation = abs(price - rolling_mean) / rolling_mean

        if deviation > self._deviation_threshold:
            return False, (
                f"Fat finger detected: price {price:.4f} deviates {deviation:.2%} "
                f"from rolling mean {rolling_mean:.4f} (threshold: {self._deviation_threshold:.0%})"
            )

        return True, None

    def _update_history(self, symbol: str, price: float) -> None:
        """
        Update the price history for a symbol.

        Args:
            symbol: Trading symbol.
            price: Price to add to history.
        """
        if symbol not in self._price_history:
            self._price_history[symbol] = deque(maxlen=self._window_size)

        self._price_history[symbol].append(price)

    def validate_tick(
        self,
        tick_data: Mapping[str, Any],
        *,
        update_history: bool = True,
    ) -> pd.DataFrame:
        """
        Validate a single tick against the schema and statistical checks.

        Performs:
        1. Schema validation (types, ranges, timezone awareness)
        2. Fat finger detection (deviation from rolling mean)

        Args:
            tick_data: Dictionary containing tick fields.
            update_history: If True, update rolling price history on success.

        Returns:
            Validated DataFrame with single row.

        Raises:
            ValidationError: If validation fails (schema or statistical).
        """
        symbol = tick_data.get("symbol", "UNKNOWN")
        price = tick_data.get("price")

        # First, check for fat finger before schema validation
        # (so we don't update history with bad prices)
        if price is not None:
            is_valid, error_msg = self._check_fat_finger(str(symbol), float(price))
            if not is_valid:
                raise ValidationError(
                    error_msg or "Fat finger check failed",
                    details={
                        "symbol": symbol,
                        "price": price,
                        "check": "fat_finger",
                        "window_size": self._window_size,
                        "threshold": self._deviation_threshold,
                    },
                )

        # Convert to DataFrame for pandera validation
        df = pd.DataFrame([tick_data])

        # Run pandera schema validation
        try:
            validated_df = TickSchema.validate(df)
        except pa.errors.SchemaError as e:
            raise ValidationError(
                f"Schema validation failed: {e}",
                details={
                    "symbol": symbol,
                    "check": "schema",
                    "pandera_error": str(e),
                },
            ) from e
        except pa.errors.SchemaErrors as e:
            raise ValidationError(
                f"Multiple schema validation errors: {e}",
                details={
                    "symbol": symbol,
                    "check": "schema",
                    "pandera_errors": str(e),
                },
            ) from e

        # Update history with valid price
        if update_history and price is not None:
            self._update_history(str(symbol), float(price))

        return validated_df

    def validate_batch(
        self,
        ticks: list[Mapping[str, Any]],
        *,
        update_history: bool = True,
    ) -> tuple[pd.DataFrame, list[tuple[int, ValidationError]]]:
        """
        Validate a batch of ticks, returning valid ticks and errors.

        Unlike validate_tick, this method does not raise on validation
        errors. Instead, it returns both valid ticks and a list of
        errors with their indices.

        Args:
            ticks: List of tick data dictionaries.
            update_history: If True, update rolling price history for valid ticks.

        Returns:
            Tuple of (valid_df, errors).
            valid_df: DataFrame containing all valid ticks.
            errors: List of (index, ValidationError) for failed ticks.
        """
        valid_rows: list[pd.DataFrame] = []
        errors: list[tuple[int, ValidationError]] = []

        for idx, tick_data in enumerate(ticks):
            try:
                valid_df = self.validate_tick(tick_data, update_history=update_history)
                valid_rows.append(valid_df)
            except ValidationError as e:
                errors.append((idx, e))

        if valid_rows:
            result_df = pd.concat(valid_rows, ignore_index=True)
        else:
            # Return empty DataFrame with correct schema
            result_df = pd.DataFrame(
                columns=["price", "size", "timestamp", "symbol", "exchange"]
            )

        return result_df, errors

