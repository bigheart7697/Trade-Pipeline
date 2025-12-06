"""
Pydantic models for database entities.

These models provide validation and serialization for market data
before insertion into TimescaleDB.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from collections.abc import Sequence


class MarketTick(BaseModel):
    """
    Represents a single market tick (trade) event.

    This model maps directly to the market_ticks hypertable in TimescaleDB.

    Attributes:
        time: Timestamp of the tick in UTC.
        symbol: Trading symbol (e.g., 'AAPL', 'MSFT').
        price: Trade price as double precision.
        size: Number of shares/contracts traded.
        exchange: Exchange where the trade occurred.

    Example:
        >>> tick = MarketTick(
        ...     time=datetime.now(timezone.utc),
        ...     symbol="AAPL",
        ...     price=178.50,
        ...     size=100,
        ...     exchange="NASDAQ"
        ... )
    """

    model_config = ConfigDict(
        frozen=True,  # Immutable for safety
        strict=True,
        extra="forbid",
    )

    time: datetime = Field(
        ...,
        description="Timestamp of the tick (UTC recommended)",
    )
    symbol: str = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Trading symbol",
    )
    price: float = Field(
        ...,
        gt=0,
        description="Trade price",
    )
    size: int = Field(
        ...,
        ge=0,
        description="Trade size (shares/contracts)",
    )
    exchange: str = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Exchange identifier",
    )

    def to_tuple(self) -> tuple[datetime, str, float, int, str]:
        """
        Convert to tuple for bulk insert operations.

        Returns:
            Tuple in column order: (time, symbol, price, size, exchange)
        """
        return (self.time, self.symbol, self.price, self.size, self.exchange)

    @classmethod
    def to_records(cls, ticks: Sequence[MarketTick]) -> list[tuple[datetime, str, float, int, str]]:
        """
        Convert a sequence of MarketTick models to records for bulk insert.

        Args:
            ticks: Sequence of MarketTick instances.

        Returns:
            List of tuples suitable for copy_records_to_table.
        """
        return [tick.to_tuple() for tick in ticks]


class TickSchema(BaseModel):
    """
    Schema for validating incoming tick data from IBKR.

    This is the lightweight validation layer used by the MarketDataProducer.
    Converts raw IBKR Ticker updates into validated data ready for queuing.

    Attributes:
        symbol: Trading symbol (e.g., 'AAPL', 'MSFT').
        price: Last trade price.
        size: Last trade size.
        exchange: Exchange where the tick occurred.
        timestamp: Tick timestamp (defaults to current UTC time).

    Example:
        >>> tick = TickSchema(
        ...     symbol="AAPL",
        ...     price=178.50,
        ...     size=100,
        ...     exchange="NASDAQ"
        ... )
        >>> market_tick = tick.to_market_tick()
    """

    model_config = ConfigDict(
        frozen=True,
        strict=False,  # Allow coercion from IBKR float types
        extra="ignore",  # Ignore extra fields from raw ticker data
    )

    symbol: str = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Trading symbol",
    )
    price: float = Field(
        ...,
        gt=0,
        description="Last trade price",
    )
    size: int = Field(
        default=0,
        ge=0,
        description="Last trade size",
    )
    exchange: str = Field(
        default="SMART",
        min_length=1,
        max_length=20,
        description="Exchange identifier",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Tick timestamp (UTC)",
    )

    @field_validator("price", mode="before")
    @classmethod
    def validate_price(cls, v: float | None) -> float:
        """Validate price is not None or NaN."""
        if v is None:
            raise ValueError("Price cannot be None")
        if isinstance(v, float) and (v != v):  # NaN check
            raise ValueError("Price cannot be NaN")
        return v

    @field_validator("size", mode="before")
    @classmethod
    def validate_size(cls, v: int | float | None) -> int:
        """Coerce size to int, defaulting to 0 if None."""
        if v is None:
            return 0
        return int(v)

    def to_market_tick(self) -> MarketTick:
        """
        Convert to MarketTick for database insertion.

        Returns:
            MarketTick model ready for batch_insert_ticks.
        """
        return MarketTick(
            time=self.timestamp,
            symbol=self.symbol,
            price=self.price,
            size=self.size,
            exchange=self.exchange,
        )

    @classmethod
    def from_ibkr_ticker(cls, symbol: str, ticker: "Ticker") -> Self | None:
        """
        Create TickSchema from ib_insync Ticker object.

        Args:
            symbol: The trading symbol.
            ticker: The ib_insync Ticker object with market data.

        Returns:
            TickSchema if valid data available, None otherwise.
        """
        # Try last price first, fall back to bid/ask midpoint
        price = ticker.last
        if price is None or (isinstance(price, float) and price != price):
            # Try midpoint if last is not available
            bid = ticker.bid
            ask = ticker.ask
            if bid is not None and ask is not None and bid > 0 and ask > 0:
                price = (bid + ask) / 2
            else:
                return None  # No valid price available

        size = ticker.lastSize if ticker.lastSize is not None else 0
        exchange = ticker.exchange if ticker.exchange else "SMART"
        timestamp = ticker.time if ticker.time else datetime.now(timezone.utc)

        try:
            return cls(
                symbol=symbol,
                price=price,
                size=int(size),
                exchange=exchange,
                timestamp=timestamp,
            )
        except (ValueError, TypeError):
            return None  # Validation failed


# Type alias for the Ticker from ib_insync (avoids import at runtime)
if TYPE_CHECKING:
    from ib_insync import Ticker

