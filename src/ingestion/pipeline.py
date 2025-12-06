"""
Market data ingestion pipeline with producer-consumer pattern.

Provides two distinct asynchronous tasks:
1. MarketDataProducer: Lightweight listener that subscribes to IBKR tick data
2. MarketDataConsumer: Batched writer that persists ticks to database

The producer and consumer communicate via an asyncio.Queue, ensuring
the listener remains extremely lightweight with no database logic.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from ib_insync import Contract, Stock
from loguru import logger

from src.database.models import TickSchema
from src.metrics import get_metrics
from src.validation.market_schema import TickValidator, ValidationError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.brokers import IBKRConnection
    from src.database import DatabaseManager


class MarketDataProducer:
    """
    Lightweight market data listener that produces ticks to a queue.

    Subscribes to live tick data from IBKR for a list of symbols.
    On every tick update, validates the data into a TickSchema and
    puts it into an asyncio.Queue for consumption.

    CRITICAL: This class is designed to be extremely lightweight.
    No database logic, no heavy processing. Just validation and queuing.

    Attributes:
        connection: The IBKR connection wrapper.
        queue: Asyncio queue for validated ticks.
        symbols: List of symbols to subscribe to.

    Example:
        >>> producer = MarketDataProducer(
        ...     connection=ibkr_conn,
        ...     queue=tick_queue,
        ...     symbols=["AAPL", "MSFT", "GOOGL"]
        ... )
        >>> await producer.start()
    """

    def __init__(
        self,
        connection: IBKRConnection,
        queue: asyncio.Queue[TickSchema],
        symbols: Sequence[str],
        *,
        exchange: str = "SMART",
        currency: str = "USD",
        fat_finger_window: int = 50,
        fat_finger_threshold: float = 0.10,
    ) -> None:
        """
        Initialize the market data producer.

        Args:
            connection: IBKR connection wrapper.
            queue: Asyncio queue to put validated ticks into.
            symbols: List of trading symbols to subscribe to.
            exchange: Default exchange for contracts (default: SMART).
            currency: Currency for contracts (default: USD).
            fat_finger_window: Rolling window size for fat finger detection (default: 50).
            fat_finger_threshold: Max deviation from rolling mean (default: 0.10 = 10%).
        """
        self._connection = connection
        self._queue = queue
        self._symbols = list(symbols)
        self._exchange = exchange
        self._currency = currency

        # Track active subscriptions
        self._contracts: dict[str, Contract] = {}
        self._running = False
        self._tick_count = 0
        self._validation_errors = 0

        # Initialize the tick validator for pandera validation with fat finger detection
        self._tick_validator = TickValidator(
            window_size=fat_finger_window,
            deviation_threshold=fat_finger_threshold,
        )

        logger.info(
            "MarketDataProducer initialized",
            symbols=self._symbols,
            exchange=exchange,
            currency=currency,
            fat_finger_window=fat_finger_window,
            fat_finger_threshold=f"{fat_finger_threshold:.0%}",
        )

    @property
    def tick_count(self) -> int:
        """Get total number of ticks processed."""
        return self._tick_count

    @property
    def validation_errors(self) -> int:
        """Get total number of validation errors encountered."""
        return self._validation_errors

    @property
    def is_running(self) -> bool:
        """Check if producer is actively running."""
        return self._running

    @property
    def tick_validator(self) -> TickValidator:
        """Get the tick validator instance."""
        return self._tick_validator

    def _create_contract(self, symbol: str) -> Stock:
        """
        Create a stock contract for the given symbol.

        Args:
            symbol: Trading symbol.

        Returns:
            Stock contract for IBKR subscription.
        """
        return Stock(symbol, self._exchange, self._currency)

    def _on_pending_tickers(self, tickers: set) -> None:
        """
        Callback for pending ticker updates from IBKR.

        This is the hot path - must be extremely fast.
        Validates tick using pandera schema and statistical checks,
        then puts into queue. No blocking operations.

        Args:
            tickers: Set of updated Ticker objects.
        """
        import time

        metrics = get_metrics()

        for ticker in tickers:
            tick_start_time = time.perf_counter()
            # Find symbol from contract
            symbol = ticker.contract.symbol if ticker.contract else None
            if symbol is None:
                continue

            # Extract raw price data from IBKR ticker
            price = ticker.last
            if price is None or (isinstance(price, float) and price != price):
                # Try midpoint if last is not available
                bid = ticker.bid
                ask = ticker.ask
                if bid is not None and ask is not None and bid > 0 and ask > 0:
                    price = (bid + ask) / 2
                else:
                    continue  # No valid price available

            size = ticker.lastSize if ticker.lastSize is not None else 0
            exchange = ticker.exchange if ticker.exchange else "SMART"
            timestamp = ticker.time if ticker.time else datetime.now(timezone.utc)

            # Ensure timestamp is timezone-aware (UTC)
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)

            # Prepare tick data for pandera validation
            tick_data = {
                "symbol": symbol,
                "price": float(price),
                "size": int(size),
                "exchange": exchange,
                "timestamp": timestamp,
            }

            # Validate using pandera schema with fat finger detection
            try:
                self._tick_validator.validate_tick(tick_data)
            except ValidationError as e:
                # Log DATA_INTEGRITY_ERROR and discard the tick - do NOT crash
                self._validation_errors += 1
                logger.error(
                    "DATA_INTEGRITY_ERROR",
                    symbol=symbol,
                    price=price,
                    error=str(e),
                    details=getattr(e, "details", {}),
                    validation_errors_total=self._validation_errors,
                )
                continue

            # Create TickSchema (pydantic) for queue - validation already passed
            try:
                tick = TickSchema(
                    symbol=symbol,
                    price=float(price),
                    size=int(size),
                    exchange=exchange,
                    timestamp=timestamp,
                )
            except Exception as e:
                # Should not happen after pandera validation, but be defensive
                self._validation_errors += 1
                logger.error(
                    "DATA_INTEGRITY_ERROR",
                    symbol=symbol,
                    price=price,
                    error=f"Pydantic validation failed: {e}",
                )
                continue

            # Non-blocking put - critical for performance
            try:
                self._queue.put_nowait(tick)
                self._tick_count += 1

                # Record metrics
                tick_latency = time.perf_counter() - tick_start_time
                metrics.inc_ticks_received(symbol)
                metrics.observe_tick_latency(tick_latency)
                metrics.set_queue_size(self._queue.qsize())
            except asyncio.QueueFull:
                logger.warning(
                    "Tick queue full, dropping tick",
                    symbol=symbol,
                    queue_size=self._queue.qsize(),
                )

    async def start(self) -> None:
        """
        Start the market data producer.

        Subscribes to market data for all configured symbols
        and begins producing ticks to the queue.

        Runs indefinitely until stop() is called.

        Raises:
            ConnectionError: If IBKR connection is not available.
        """
        if self._running:
            logger.warning("MarketDataProducer already running")
            return

        # Wait for connection to be ready
        logger.info("Waiting for IBKR connection...")
        await self._connection.wait_for_connection(timeout=30.0)
        self._connection.require_connection()

        self._running = True
        ib = self._connection.ib

        # Register the pending tickers callback
        ib.pendingTickersEvent += self._on_pending_tickers

        try:
            # Create and qualify contracts
            contracts = [self._create_contract(symbol) for symbol in self._symbols]
            qualified = await self._connection.qualify_contracts(*contracts)

            # Subscribe to market data for each qualified contract
            for contract in qualified:
                symbol = contract.symbol
                self._contracts[symbol] = contract

                # Request live market data (streaming)
                ib.reqMktData(contract, "", False, False)
                logger.info(f"Subscribed to market data: {symbol}")

            logger.success(
                "MarketDataProducer started",
                subscriptions=len(self._contracts),
                symbols=list(self._contracts.keys()),
            )

            # Keep running - the callback handles all tick processing
            # This loop just keeps the producer alive and handles reconnection
            while self._running:
                if not self._connection.is_connected:
                    logger.warning("Connection lost, waiting for reconnection...")
                    await self._connection.wait_for_connection(timeout=60.0)
                    # Resubscribe after reconnection
                    await self._resubscribe()

                await asyncio.sleep(1.0)  # Health check interval

        except asyncio.CancelledError:
            logger.info("MarketDataProducer cancelled")
            raise
        finally:
            await self.stop()

    async def _resubscribe(self) -> None:
        """Resubscribe to market data after reconnection."""
        if not self._connection.is_connected:
            return

        ib = self._connection.ib
        for symbol, contract in self._contracts.items():
            try:
                ib.reqMktData(contract, "", False, False)
                logger.info(f"Resubscribed to market data: {symbol}")
            except Exception as e:
                logger.error(f"Failed to resubscribe to {symbol}: {e}")

    async def stop(self) -> None:
        """
        Stop the market data producer.

        Cancels all market data subscriptions and cleans up resources.
        """
        if not self._running:
            return

        self._running = False
        logger.info("Stopping MarketDataProducer...")

        try:
            if self._connection.is_connected:
                ib = self._connection.ib

                # Unregister callback
                ib.pendingTickersEvent -= self._on_pending_tickers

                # Cancel market data subscriptions
                for symbol, contract in self._contracts.items():
                    try:
                        ib.cancelMktData(contract)
                        logger.debug(f"Cancelled market data: {symbol}")
                    except Exception as e:
                        logger.warning(f"Error cancelling market data for {symbol}: {e}")

        except Exception as e:
            logger.error(f"Error during producer shutdown: {e}")

        self._contracts.clear()
        logger.info(
            "MarketDataProducer stopped",
            total_ticks_processed=self._tick_count,
            total_validation_errors=self._validation_errors,
        )


class MarketDataConsumer:
    """
    Batched market data consumer that persists ticks to database.

    Reads validated ticks from the asyncio.Queue and batches them
    for efficient database insertion. Uses a dual threshold:
    - Batch size threshold (e.g., 100 ticks)
    - Time threshold (e.g., 1 second)

    Whichever comes first triggers a database write.

    Attributes:
        db_manager: Database manager for persistence.
        queue: Asyncio queue to consume ticks from.
        batch_size: Maximum batch size before flush.
        flush_interval: Maximum time before flush (seconds).

    Example:
        >>> consumer = MarketDataConsumer(
        ...     db_manager=db,
        ...     queue=tick_queue,
        ...     batch_size=100,
        ...     flush_interval=1.0
        ... )
        >>> await consumer.start()
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        queue: asyncio.Queue[TickSchema],
        *,
        batch_size: int = 100,
        flush_interval: float = 1.0,
    ) -> None:
        """
        Initialize the market data consumer.

        Args:
            db_manager: Database manager for persistence.
            queue: Asyncio queue to consume ticks from.
            batch_size: Maximum number of ticks before flush (default: 100).
            flush_interval: Maximum seconds before flush (default: 1.0).
        """
        self._db_manager = db_manager
        self._queue = queue
        self._batch_size = batch_size
        self._flush_interval = flush_interval

        # Internal state
        self._buffer: list[TickSchema] = []
        self._running = False
        self._total_inserted = 0
        self._total_batches = 0

        logger.info(
            "MarketDataConsumer initialized",
            batch_size=batch_size,
            flush_interval=flush_interval,
        )

    @property
    def total_inserted(self) -> int:
        """Get total number of ticks inserted."""
        return self._total_inserted

    @property
    def total_batches(self) -> int:
        """Get total number of batches written."""
        return self._total_batches

    @property
    def buffer_size(self) -> int:
        """Get current buffer size."""
        return len(self._buffer)

    @property
    def is_running(self) -> bool:
        """Check if consumer is actively running."""
        return self._running

    async def _flush_buffer(self) -> None:
        """
        Flush the current buffer to the database.

        Converts TickSchema objects to MarketTick and performs batch insert.
        """
        if not self._buffer:
            return

        batch = self._buffer.copy()
        self._buffer.clear()

        try:
            # Convert to MarketTick for database insertion
            market_ticks = [tick.to_market_tick() for tick in batch]

            # Batch insert using COPY protocol
            count = await self._db_manager.batch_insert_ticks(market_ticks)

            self._total_inserted += count
            self._total_batches += 1

            # Record metrics
            metrics = get_metrics()
            metrics.inc_ticks_inserted(count)

            logger.debug(
                "Flushed tick batch",
                batch_size=len(batch),
                inserted=count,
                total_inserted=self._total_inserted,
                total_batches=self._total_batches,
            )

        except Exception as e:
            logger.error(
                "Failed to flush tick batch",
                batch_size=len(batch),
                error=str(e),
            )
            # Re-add failed batch to buffer for retry
            # Note: This could cause ordering issues, but preserves data
            self._buffer = batch + self._buffer

    async def start(self) -> None:
        """
        Start the market data consumer.

        Continuously reads from the queue and batches ticks for
        database insertion. Uses dual threshold (count/time) for flushing.

        Runs indefinitely until stop() is called.
        """
        if self._running:
            logger.warning("MarketDataConsumer already running")
            return

        self._running = True
        logger.success("MarketDataConsumer started")

        try:
            while self._running:
                try:
                    # Wait for tick with timeout (flush interval)
                    tick = await asyncio.wait_for(
                        self._queue.get(),
                        timeout=self._flush_interval,
                    )

                    # Add to buffer
                    self._buffer.append(tick)

                    # Flush if batch size reached
                    if len(self._buffer) >= self._batch_size:
                        await self._flush_buffer()

                except asyncio.TimeoutError:
                    # Timeout reached - flush whatever we have
                    if self._buffer:
                        await self._flush_buffer()

        except asyncio.CancelledError:
            logger.info("MarketDataConsumer cancelled, flushing remaining buffer...")
            await self._flush_buffer()
            raise
        finally:
            # Final flush on stop
            await self._flush_buffer()
            self._running = False
            logger.info(
                "MarketDataConsumer stopped",
                total_inserted=self._total_inserted,
                total_batches=self._total_batches,
            )

    async def stop(self) -> None:
        """
        Stop the market data consumer.

        Flushes any remaining buffered ticks before stopping.
        """
        if not self._running:
            return

        logger.info("Stopping MarketDataConsumer...")
        self._running = False

        # Final flush
        await self._flush_buffer()


class DataIngestionPipeline:
    """
    Orchestrates the complete data ingestion pipeline.

    Combines MarketDataProducer and MarketDataConsumer into a
    unified pipeline with proper lifecycle management.

    Example:
        >>> async with DataIngestionPipeline(
        ...     ibkr_connection=conn,
        ...     db_manager=db,
        ...     symbols=["AAPL", "MSFT"]
        ... ) as pipeline:
        ...     await pipeline.run()
    """

    def __init__(
        self,
        ibkr_connection: IBKRConnection,
        db_manager: DatabaseManager,
        symbols: Sequence[str],
        *,
        queue_size: int = 10000,
        batch_size: int = 100,
        flush_interval: float = 1.0,
        exchange: str = "SMART",
        currency: str = "USD",
        fat_finger_window: int = 50,
        fat_finger_threshold: float = 0.10,
    ) -> None:
        """
        Initialize the data ingestion pipeline.

        Args:
            ibkr_connection: IBKR connection wrapper.
            db_manager: Database manager for persistence.
            symbols: List of symbols to subscribe to.
            queue_size: Maximum queue size (default: 10000).
            batch_size: Batch size for database writes (default: 100).
            flush_interval: Flush interval in seconds (default: 1.0).
            exchange: Exchange for contracts (default: SMART).
            currency: Currency for contracts (default: USD).
            fat_finger_window: Rolling window for fat finger detection (default: 50).
            fat_finger_threshold: Max deviation from rolling mean (default: 0.10 = 10%).
        """
        self._connection = ibkr_connection
        self._db_manager = db_manager
        self._symbols = list(symbols)

        # Create the shared queue
        self._queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=queue_size)

        # Create producer and consumer
        self._producer = MarketDataProducer(
            connection=ibkr_connection,
            queue=self._queue,
            symbols=symbols,
            exchange=exchange,
            currency=currency,
            fat_finger_window=fat_finger_window,
            fat_finger_threshold=fat_finger_threshold,
        )

        self._consumer = MarketDataConsumer(
            db_manager=db_manager,
            queue=self._queue,
            batch_size=batch_size,
            flush_interval=flush_interval,
        )

        logger.info(
            "DataIngestionPipeline initialized",
            symbols=self._symbols,
            queue_size=queue_size,
            batch_size=batch_size,
            flush_interval=flush_interval,
            fat_finger_window=fat_finger_window,
            fat_finger_threshold=f"{fat_finger_threshold:.0%}",
        )

    @property
    def producer(self) -> MarketDataProducer:
        """Get the market data producer."""
        return self._producer

    @property
    def consumer(self) -> MarketDataConsumer:
        """Get the market data consumer."""
        return self._consumer

    @property
    def queue(self) -> asyncio.Queue[TickSchema]:
        """Get the tick queue."""
        return self._queue

    async def run(self) -> None:
        """
        Run the pipeline until cancelled.

        Starts both producer and consumer as concurrent tasks
        using asyncio.gather(). Handles graceful shutdown.
        """
        logger.info("Starting DataIngestionPipeline...")

        try:
            # Run producer and consumer concurrently
            await asyncio.gather(
                self._producer.start(),
                self._consumer.start(),
            )
        except asyncio.CancelledError:
            logger.info("DataIngestionPipeline cancelled")
            raise
        finally:
            await self.stop()

    async def stop(self) -> None:
        """Stop the pipeline gracefully."""
        logger.info("Stopping DataIngestionPipeline...")

        # Stop producer first to stop new ticks
        await self._producer.stop()

        # Then stop consumer (will flush remaining buffer)
        await self._consumer.stop()

        logger.info(
            "DataIngestionPipeline stopped",
            producer_ticks=self._producer.tick_count,
            consumer_inserted=self._consumer.total_inserted,
        )

    async def __aenter__(self) -> "DataIngestionPipeline":
        """Async context manager entry."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Async context manager exit."""
        await self.stop()

