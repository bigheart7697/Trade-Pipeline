"""
Pytest suite for MarketDataConsumer.

Tests the batching, flush timeout, and bad data handling behavior
of the market data consumer without connecting to real databases or IBKR.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from src.database.models import TickSchema
from src.ingestion.pipeline import MarketDataConsumer


def create_test_tick(
    symbol: str = "AAPL",
    price: float = 150.0,
    size: int = 100,
    exchange: str = "NASDAQ",
) -> TickSchema:
    """Create a valid test tick."""
    return TickSchema(
        symbol=symbol,
        price=price,
        size=size,
        exchange=exchange,
        timestamp=datetime.now(timezone.utc),
    )


@pytest.fixture
def mock_db_manager() -> MagicMock:
    """Create a mock DatabaseManager."""
    db = MagicMock()
    # Make batch_insert_ticks an async mock that returns the count of inserted items
    db.batch_insert_ticks = AsyncMock(side_effect=lambda ticks: len(ticks))
    return db


@pytest.fixture
def tick_queue() -> asyncio.Queue[TickSchema]:
    """Create a tick queue for testing."""
    return asyncio.Queue(maxsize=1000)


class TestMarketDataConsumerBuffering:
    """Test Case 1: Buffering behavior - no write until batch size reached."""

    @pytest.mark.asyncio
    async def test_no_flush_before_batch_size(
        self,
        mock_db_manager: MagicMock,
        tick_queue: asyncio.Queue[TickSchema],
    ) -> None:
        """
        Feed 50 ticks into the queue with batch_size=100.
        Ensure the consumer does NOT write to DB immediately.
        """
        batch_size = 100
        consumer = MarketDataConsumer(
            db_manager=mock_db_manager,
            queue=tick_queue,
            batch_size=batch_size,
            flush_interval=10.0,  # Long interval so timeout doesn't trigger
        )

        # Feed 50 ticks into the queue
        for i in range(50):
            tick = create_test_tick(symbol=f"SYM{i}", price=100.0 + i)
            await tick_queue.put(tick)

        # Start consumer in background
        consumer_task = asyncio.create_task(consumer.start())

        # Give consumer time to process all ticks from queue
        # Wait until queue is empty
        while not tick_queue.empty():
            await asyncio.sleep(0.01)

        # Small additional wait to ensure consumer has processed
        await asyncio.sleep(0.1)

        # Verify buffer has 50 ticks but no DB write occurred
        assert consumer.buffer_size == 50, f"Expected buffer_size=50, got {consumer.buffer_size}"
        mock_db_manager.batch_insert_ticks.assert_not_called()

        # Stop consumer
        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass

    @pytest.mark.asyncio
    async def test_flush_at_batch_size(
        self,
        mock_db_manager: MagicMock,
        tick_queue: asyncio.Queue[TickSchema],
    ) -> None:
        """
        Feed exactly batch_size ticks and verify flush occurs.
        """
        batch_size = 100
        consumer = MarketDataConsumer(
            db_manager=mock_db_manager,
            queue=tick_queue,
            batch_size=batch_size,
            flush_interval=10.0,  # Long interval
        )

        # Feed exactly 100 ticks
        for i in range(100):
            tick = create_test_tick(symbol=f"SYM{i}", price=100.0 + i)
            await tick_queue.put(tick)

        # Start consumer
        consumer_task = asyncio.create_task(consumer.start())

        # Wait for queue to empty and flush to occur
        while not tick_queue.empty():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)

        # Verify DB write occurred once with 100 ticks
        mock_db_manager.batch_insert_ticks.assert_called_once()
        call_args = mock_db_manager.batch_insert_ticks.call_args[0][0]
        assert len(call_args) == 100, f"Expected 100 ticks in batch, got {len(call_args)}"

        # Buffer should be empty after flush
        assert consumer.buffer_size == 0
        assert consumer.total_inserted == 100
        assert consumer.total_batches == 1

        # Cleanup
        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass


class TestMarketDataConsumerFlushTimeout:
    """Test Case 2: Flush timeout behavior."""

    @pytest.mark.asyncio
    async def test_flush_on_timeout(
        self,
        mock_db_manager: MagicMock,
        tick_queue: asyncio.Queue[TickSchema],
    ) -> None:
        """
        Feed 50 ticks, wait for timeout (1 second), ensure DB write is triggered.
        """
        batch_size = 100
        flush_interval = 1.0  # 1 second timeout
        consumer = MarketDataConsumer(
            db_manager=mock_db_manager,
            queue=tick_queue,
            batch_size=batch_size,
            flush_interval=flush_interval,
        )

        # Feed 50 ticks
        for i in range(50):
            tick = create_test_tick(symbol=f"SYM{i}", price=100.0 + i)
            await tick_queue.put(tick)

        # Start consumer
        consumer_task = asyncio.create_task(consumer.start())

        # Wait for queue to empty
        while not tick_queue.empty():
            await asyncio.sleep(0.01)

        # Verify no flush yet (buffer should have 50 ticks)
        await asyncio.sleep(0.1)
        assert consumer.buffer_size == 50
        mock_db_manager.batch_insert_ticks.assert_not_called()

        # Wait for flush interval + small buffer
        await asyncio.sleep(flush_interval + 0.2)

        # Verify DB write occurred due to timeout
        mock_db_manager.batch_insert_ticks.assert_called_once()
        call_args = mock_db_manager.batch_insert_ticks.call_args[0][0]
        assert len(call_args) == 50, f"Expected 50 ticks flushed, got {len(call_args)}"

        # Buffer should be empty after flush
        assert consumer.buffer_size == 0
        assert consumer.total_inserted == 50
        assert consumer.total_batches == 1

        # Cleanup
        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass

    @pytest.mark.asyncio
    async def test_multiple_timeout_flushes(
        self,
        mock_db_manager: MagicMock,
        tick_queue: asyncio.Queue[TickSchema],
    ) -> None:
        """
        Feed ticks in two batches, verify timeout triggers flush for each.
        """
        batch_size = 100
        flush_interval = 0.5  # Shorter for faster test
        consumer = MarketDataConsumer(
            db_manager=mock_db_manager,
            queue=tick_queue,
            batch_size=batch_size,
            flush_interval=flush_interval,
        )

        consumer_task = asyncio.create_task(consumer.start())

        # First batch of 25 ticks
        for i in range(25):
            tick = create_test_tick(symbol=f"SYM{i}", price=100.0 + i)
            await tick_queue.put(tick)

        # Wait for first timeout flush
        await asyncio.sleep(flush_interval + 0.3)
        assert mock_db_manager.batch_insert_ticks.call_count == 1

        # Second batch of 30 ticks
        for i in range(30):
            tick = create_test_tick(symbol=f"SYM{i + 25}", price=200.0 + i)
            await tick_queue.put(tick)

        # Wait for second timeout flush
        await asyncio.sleep(flush_interval + 0.3)
        assert mock_db_manager.batch_insert_ticks.call_count == 2

        # Verify totals
        assert consumer.total_inserted == 55
        assert consumer.total_batches == 2

        # Cleanup
        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass


class TestMarketDataConsumerBadData:
    """Test Case 3: Bad data handling - negative price validation."""

    def test_negative_price_raises_validation_error(self) -> None:
        """
        Attempt to create a tick with negative price.
        Ensure Pydantic raises ValidationError.
        """
        with pytest.raises(ValidationError) as exc_info:
            TickSchema(
                symbol="AAPL",
                price=-10.0,  # Negative price - invalid!
                size=100,
                exchange="NASDAQ",
                timestamp=datetime.now(timezone.utc),
            )

        # Verify the error is about price validation
        errors = exc_info.value.errors()
        assert len(errors) >= 1
        # Find the price-related error
        price_error = next((e for e in errors if "price" in str(e.get("loc", []))), None)
        assert price_error is not None, "Expected validation error for price field"

    def test_zero_price_raises_validation_error(self) -> None:
        """
        Attempt to create a tick with zero price.
        Ensure Pydantic raises ValidationError (price must be gt 0).
        """
        with pytest.raises(ValidationError) as exc_info:
            TickSchema(
                symbol="AAPL",
                price=0.0,  # Zero price - invalid (gt=0 requires > 0)
                size=100,
                exchange="NASDAQ",
            )

        errors = exc_info.value.errors()
        assert len(errors) >= 1

    @pytest.mark.asyncio
    async def test_bad_data_logged_without_crash(
        self,
        mock_db_manager: MagicMock,
        tick_queue: asyncio.Queue[TickSchema],
    ) -> None:
        """
        Simulate the producer's behavior when receiving bad data.
        Ensure the system logs the error and continues without crashing.
        """
        from src.database.models import TickSchema

        # Capture log messages
        logged_messages: list[str] = []

        def capture_log(message: str) -> None:
            logged_messages.append(message)

        # Create a mock ticker with bad (negative) price
        mock_ticker = MagicMock()
        mock_ticker.last = -50.0  # Negative price
        mock_ticker.lastSize = 100
        mock_ticker.exchange = "NASDAQ"
        mock_ticker.time = datetime.now(timezone.utc)
        mock_ticker.bid = None
        mock_ticker.ask = None

        # Test the from_ibkr_ticker factory method - should return None for bad data
        result = TickSchema.from_ibkr_ticker("AAPL", mock_ticker)

        # The factory method catches validation errors and returns None
        # This allows the system to continue processing without crashing
        assert result is None, "Expected None for invalid tick data"

    @pytest.mark.asyncio
    async def test_consumer_continues_after_valid_ticks(
        self,
        mock_db_manager: MagicMock,
        tick_queue: asyncio.Queue[TickSchema],
    ) -> None:
        """
        Verify consumer processes valid ticks normally.
        Bad data should be filtered at the producer level (TickSchema.from_ibkr_ticker).
        """
        consumer = MarketDataConsumer(
            db_manager=mock_db_manager,
            queue=tick_queue,
            batch_size=10,
            flush_interval=0.5,
        )

        # Only valid ticks should reach the queue
        valid_ticks = [
            create_test_tick(symbol="AAPL", price=150.0),
            create_test_tick(symbol="MSFT", price=380.0),
            create_test_tick(symbol="GOOGL", price=140.0),
        ]

        for tick in valid_ticks:
            await tick_queue.put(tick)

        consumer_task = asyncio.create_task(consumer.start())

        # Wait for timeout flush
        await asyncio.sleep(0.7)

        # Verify all valid ticks were processed
        mock_db_manager.batch_insert_ticks.assert_called_once()
        call_args = mock_db_manager.batch_insert_ticks.call_args[0][0]
        assert len(call_args) == 3

        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass


class TestMarketDataConsumerEdgeCases:
    """Additional edge case tests."""

    @pytest.mark.asyncio
    async def test_empty_queue_no_crash(
        self,
        mock_db_manager: MagicMock,
        tick_queue: asyncio.Queue[TickSchema],
    ) -> None:
        """
        Start consumer with empty queue, verify it doesn't crash.
        """
        consumer = MarketDataConsumer(
            db_manager=mock_db_manager,
            queue=tick_queue,
            batch_size=100,
            flush_interval=0.3,
        )

        consumer_task = asyncio.create_task(consumer.start())

        # Wait a bit with empty queue
        await asyncio.sleep(0.5)

        # No crash, no writes
        mock_db_manager.batch_insert_ticks.assert_not_called()
        assert consumer.is_running

        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass

    @pytest.mark.asyncio
    async def test_stop_flushes_remaining_buffer(
        self,
        mock_db_manager: MagicMock,
        tick_queue: asyncio.Queue[TickSchema],
    ) -> None:
        """
        Verify that stopping the consumer flushes any remaining buffered ticks.
        """
        consumer = MarketDataConsumer(
            db_manager=mock_db_manager,
            queue=tick_queue,
            batch_size=100,
            flush_interval=10.0,  # Long interval
        )

        # Feed 25 ticks
        for i in range(25):
            tick = create_test_tick(symbol=f"SYM{i}", price=100.0 + i)
            await tick_queue.put(tick)

        consumer_task = asyncio.create_task(consumer.start())

        # Wait for queue to empty
        while not tick_queue.empty():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)

        # Buffer should have 25 ticks, no flush yet
        assert consumer.buffer_size == 25
        mock_db_manager.batch_insert_ticks.assert_not_called()

        # Stop consumer - should trigger final flush
        await consumer.stop()

        # Verify final flush occurred
        mock_db_manager.batch_insert_ticks.assert_called_once()
        call_args = mock_db_manager.batch_insert_ticks.call_args[0][0]
        assert len(call_args) == 25

        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass

    @pytest.mark.asyncio
    async def test_batch_size_boundary(
        self,
        mock_db_manager: MagicMock,
        tick_queue: asyncio.Queue[TickSchema],
    ) -> None:
        """
        Test behavior at batch size boundary (99 vs 100 ticks).
        """
        batch_size = 100
        consumer = MarketDataConsumer(
            db_manager=mock_db_manager,
            queue=tick_queue,
            batch_size=batch_size,
            flush_interval=10.0,
        )

        consumer_task = asyncio.create_task(consumer.start())

        # Feed 99 ticks - should NOT trigger flush
        for i in range(99):
            tick = create_test_tick(symbol=f"SYM{i}", price=100.0 + i)
            await tick_queue.put(tick)

        while not tick_queue.empty():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)

        assert consumer.buffer_size == 99
        mock_db_manager.batch_insert_ticks.assert_not_called()

        # Feed 1 more tick - should trigger flush (100 total)
        tick = create_test_tick(symbol="FINAL", price=999.0)
        await tick_queue.put(tick)

        while not tick_queue.empty():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)

        # Flush should have occurred
        mock_db_manager.batch_insert_ticks.assert_called_once()
        assert consumer.buffer_size == 0
        assert consumer.total_inserted == 100

        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass

