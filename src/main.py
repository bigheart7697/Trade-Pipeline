"""
Trade Pipeline - Main Entry Point.

Initializes the database pool, connects to IBKR, and runs the
data ingestion pipeline using asyncio.gather().

Usage:
    python -m src.main

    Or with custom symbols:
    TRADING_SYMBOLS="AAPL,MSFT,GOOGL" python -m src.main
"""

from __future__ import annotations

import asyncio
import signal
import sys
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from loguru import logger

from src.brokers import BrokerConnection, IBKRConnection, create_broker_connection
from src.config import get_settings
from src.database import DatabaseManager
from src.health import HealthCheckServer
from src.ingestion import MarketDataConsumer, MarketDataProducer
from src.logging_setup import setup_logging
from src.strategies import BollingerReversionStrategy
from src.utils.watchdog import get_watchdog

if TYPE_CHECKING:
    from src.database.models import TickSchema
    from src.interfaces import IStrategy


# Default symbols to subscribe to (can be overridden via environment)
DEFAULT_SYMBOLS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]

# Graceful shutdown timeout in seconds
SHUTDOWN_TIMEOUT = 30.0

# Systemd watchdog heartbeat interval in seconds
# Should be less than WatchdogSec (30s) to ensure timely heartbeats
WATCHDOG_INTERVAL = 10.0


class TradePipeline:
    """
    Main application orchestrator for the Trade Pipeline.

    Manages lifecycle of all components:
    - Database connection pool
    - IBKR connection with auto-reconnect
    - Market data producer (listener)
    - Market data consumer (writer)

    Example:
        >>> pipeline = TradePipeline(symbols=["AAPL", "MSFT"])
        >>> await pipeline.run()
    """

    def __init__(
        self,
        symbols: list[str] | None = None,
        *,
        queue_size: int = 10000,
        batch_size: int = 100,
        flush_interval: float = 1.0,
        shutdown_timeout: float = SHUTDOWN_TIMEOUT,
    ) -> None:
        """
        Initialize the Trade Pipeline.

        Args:
            symbols: List of symbols to subscribe to. Uses DEFAULT_SYMBOLS if None.
            queue_size: Maximum tick queue size (default: 10000).
            batch_size: Batch size for database writes (default: 100).
            flush_interval: Flush interval in seconds (default: 1.0).
            shutdown_timeout: Timeout for graceful shutdown in seconds (default: 30.0).
        """
        self._settings = get_settings()
        self._symbols = symbols or DEFAULT_SYMBOLS
        self._queue_size = queue_size
        self._batch_size = batch_size
        self._flush_interval = flush_interval
        self._shutdown_timeout = shutdown_timeout

        # Components (initialized in startup)
        self._db_manager: DatabaseManager | None = None
        self._ibkr_connection: BrokerConnection | None = None
        self._producer: MarketDataProducer | None = None
        self._consumer: MarketDataConsumer | None = None
        self._queue: asyncio.Queue[TickSchema] | None = None

        # Strategy instances (one per symbol)
        self._strategies: dict[str, IStrategy] = {}

        # Shutdown coordination
        self._shutdown_event = asyncio.Event()
        self._shutdown_in_progress = False

        # Systemd watchdog integration
        self._watchdog = get_watchdog()
        self._heartbeat_task: asyncio.Task[None] | None = None

        # Health monitoring
        self._startup_time: datetime | None = None
        self._last_tick_timestamp: datetime | None = None
        self._health_server: HealthCheckServer | None = None

        # NOTE: When StrategyEngine is implemented, inject self._strategies into it
        # Example: self._strategy_engine = StrategyEngine(strategies=self._strategies)

        logger.info(
            "TradePipeline initialized",
            symbols=self._symbols,
            queue_size=queue_size,
            batch_size=batch_size,
            flush_interval=flush_interval,
            shutdown_timeout=shutdown_timeout,
            environment=self._settings.trading.environment,
            trading_mode=self._settings.trading.mode,
        )

    def _handle_signal(self, signum: int, frame: object) -> None:
        """
        Signal handler callback for SIGINT and SIGTERM.

        This is safe to call from signal context - it only sets an event.

        Args:
            signum: Signal number received.
            frame: Current stack frame (unused).
        """
        sig_name = signal.Signals(signum).name
        if self._shutdown_in_progress:
            logger.warning(f"Received {sig_name} again, shutdown already in progress")
            return

        logger.warning(f"Received signal {sig_name}, initiating graceful shutdown...")
        self._shutdown_in_progress = True

        # Thread-safe way to set the event from signal handler
        try:
            loop = asyncio.get_running_loop()
            loop.call_soon_threadsafe(self._shutdown_event.set)
        except RuntimeError:
            # No running loop, set directly
            self._shutdown_event.set()

    def _setup_signal_handlers(self) -> None:
        """
        Setup signal handlers for graceful shutdown.

        Works on both Unix and Windows platforms.
        """
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self._handle_signal)
                logger.debug(f"Registered handler for {sig.name}")
            except (ValueError, OSError) as e:
                logger.warning(f"Could not register handler for {sig.name}: {e}")

    async def _initialize_components(self) -> None:
        """Initialize all pipeline components."""
        logger.info("Initializing pipeline components...")

        # Initialize database manager and connect
        self._db_manager = DatabaseManager(self._settings.database)
        await self._db_manager.connect()
        logger.success("Database connection pool established")

        # Health check
        if await self._db_manager.health_check():
            logger.success("Database health check passed")
        else:
            raise RuntimeError("Database health check failed")

        # Initialize broker connection (real IBKR or mock based on TRADING_MODE)
        self._ibkr_connection = create_broker_connection(
            ibkr_settings=self._settings.ibkr,
            trading_settings=self._settings.trading,
            auto_reconnect=True,
        )
        await self._ibkr_connection.connect()

        if self._settings.trading.mode == "SHADOW":
            logger.success("Mock broker connection established (SHADOW mode)")
        else:
            logger.success("IBKR connection established (LIVE mode)")

        # Initialize strategies (one per symbol) using config values
        strategy_config = self._settings.strategy
        for symbol in self._symbols:
            strategy = BollingerReversionStrategy(
                symbol=symbol,
                window=strategy_config.window,
                std_dev=strategy_config.std_dev,
                exit_std_dev=strategy_config.exit_std_dev,
            )
            self._strategies[symbol] = strategy
            logger.info(
                "Strategy initialized",
                symbol=symbol,
                strategy_type="BollingerReversionStrategy",
                window=strategy_config.window,
                std_dev=strategy_config.std_dev,
            )

        logger.success(
            f"Initialized {len(self._strategies)} BollingerReversionStrategy instances"
        )

        # Create shared tick queue
        self._queue = asyncio.Queue(maxsize=self._queue_size)

        # Create producer (listener)
        self._producer = MarketDataProducer(
            connection=self._ibkr_connection,
            queue=self._queue,
            symbols=self._symbols,
        )

        # Create consumer (writer)
        self._consumer = MarketDataConsumer(
            db_manager=self._db_manager,
            queue=self._queue,
            batch_size=self._batch_size,
            flush_interval=self._flush_interval,
        )

        logger.success("All pipeline components initialized")

    async def _drain_queue(self) -> int:
        """
        Drain all remaining items from the queue and flush to database.

        This ensures no data is lost during shutdown by processing all
        queued ticks that haven't been consumed yet.

        Returns:
            Number of ticks drained from the queue.
        """
        if self._queue is None or self._consumer is None or self._db_manager is None:
            return 0

        drained_count = 0
        remaining_ticks: list[TickSchema] = []

        # Drain all items from the queue (non-blocking)
        while True:
            try:
                tick = self._queue.get_nowait()
                remaining_ticks.append(tick)
                drained_count += 1
            except asyncio.QueueEmpty:
                break

        if not remaining_ticks:
            logger.info("Queue was empty, nothing to drain")
            return 0

        logger.info(f"Draining {drained_count} ticks from queue...")

        try:
            # Convert to MarketTick and batch insert
            market_ticks = [tick.to_market_tick() for tick in remaining_ticks]
            inserted = await self._db_manager.batch_insert_ticks(market_ticks)
            logger.success(f"Successfully drained and flushed {inserted} ticks to database")
            return inserted
        except Exception as e:
            logger.error(f"Failed to flush drained ticks: {e}", exc_info=True)
            # Log the count of lost ticks for visibility
            logger.error(f"POTENTIAL DATA LOSS: {drained_count} ticks could not be flushed")
            return 0

    async def _graceful_shutdown(self) -> None:
        """
        Perform graceful shutdown with queue draining.

        Ensures all data is flushed to the database before components
        are disconnected.
        """
        logger.info("=" * 40)
        logger.info("GRACEFUL SHUTDOWN INITIATED")
        logger.info("=" * 40)

        # Step 1: Stop producer (stop receiving new ticks)
        if self._producer is not None:
            try:
                logger.info("Step 1/4: Stopping producer...")
                await self._producer.stop()
                logger.success("Producer stopped")
            except Exception as e:
                logger.error(f"Error stopping producer: {e}")

        # Step 2: Drain remaining queue items
        logger.info("Step 2/4: Draining queue...")
        drained = await self._drain_queue()

        # Step 3: Stop consumer (flush its internal buffer)
        if self._consumer is not None:
            try:
                logger.info("Step 3/4: Stopping consumer and flushing buffer...")
                await self._consumer.stop()
                logger.success("Consumer stopped and buffer flushed")
            except Exception as e:
                logger.error(f"Error stopping consumer: {e}")

        # Step 4: Disconnect external services
        logger.info("Step 4/4: Disconnecting services...")

        if self._ibkr_connection is not None:
            try:
                await self._ibkr_connection.disconnect()
                logger.success("IBKR disconnected")
            except Exception as e:
                logger.error(f"Error disconnecting from IBKR: {e}")

        if self._db_manager is not None:
            try:
                await self._db_manager.disconnect()
                logger.success("Database disconnected")
            except Exception as e:
                logger.error(f"Error disconnecting from database: {e}")

        logger.info("=" * 40)
        logger.info("GRACEFUL SHUTDOWN COMPLETE")
        logger.info("=" * 40)

    async def _shutdown_with_timeout(self) -> None:
        """
        Perform graceful shutdown with a timeout.

        If the shutdown takes longer than the configured timeout,
        logs a warning but continues (components may be force-closed).
        """
        try:
            await asyncio.wait_for(
                self._graceful_shutdown(),
                timeout=self._shutdown_timeout,
            )
        except asyncio.TimeoutError:
            logger.error(
                f"Graceful shutdown timed out after {self._shutdown_timeout}s. "
                "Some data may not have been flushed."
            )

    async def _run_pipeline(self) -> None:
        """
        Run the producer and consumer tasks concurrently.

        Uses asyncio.gather() to run both tasks. If either fails,
        both are cancelled. Handles shutdown signals gracefully.
        """
        if self._producer is None or self._consumer is None:
            raise RuntimeError("Components not initialized")

        logger.info("Starting data ingestion pipeline...")

        # Create tasks for producer and consumer
        producer_task = asyncio.create_task(
            self._producer.start(),
            name="market_data_producer",
        )
        consumer_task = asyncio.create_task(
            self._consumer.start(),
            name="market_data_consumer",
        )

        # Create shutdown monitor task
        async def shutdown_monitor() -> None:
            await self._shutdown_event.wait()
            logger.info("Shutdown signal detected, stopping pipeline tasks...")
            # Cancel producer first to stop new ticks from being added
            producer_task.cancel()
            # Give consumer a moment to process remaining items before cancelling
            await asyncio.sleep(0.1)
            consumer_task.cancel()

        monitor_task = asyncio.create_task(
            shutdown_monitor(),
            name="shutdown_monitor",
        )

        try:
            # Wait for all tasks, capturing exceptions instead of raising
            results = await asyncio.gather(
                producer_task,
                consumer_task,
                return_exceptions=True,
            )

            # Log any non-cancellation exceptions
            for i, result in enumerate(results):
                if isinstance(result, Exception) and not isinstance(
                    result, asyncio.CancelledError
                ):
                    task_name = ["producer", "consumer"][i]
                    logger.error(f"Task {task_name} failed with error: {result}")

        except asyncio.CancelledError:
            logger.info("Pipeline tasks cancelled")
        finally:
            # Cancel monitor task if still running
            monitor_task.cancel()
            try:
                await monitor_task
            except asyncio.CancelledError:
                pass

    async def _heartbeat_task(self) -> None:
        """
        Background task that sends watchdog heartbeats to systemd.

        Runs continuously, sending WATCHDOG=1 notifications every
        WATCHDOG_INTERVAL seconds (default: 10s). This keeps systemd
        informed that the service is healthy and responsive.

        The task runs until cancelled during shutdown.
        """
        logger.info(
            "Starting systemd watchdog heartbeat task",
            interval_seconds=WATCHDOG_INTERVAL,
        )
        try:
            while True:
                self._watchdog.beat()
                await asyncio.sleep(WATCHDOG_INTERVAL)
        except asyncio.CancelledError:
            logger.debug("Heartbeat task cancelled")
            raise

    async def _start_health_server(self) -> None:
        """
        Start the health check HTTP server.

        Creates and starts the health check server using settings
        from the configuration.
        """
        health_settings = self._settings.health
        self._health_server = HealthCheckServer(
            pipeline=self,
            host=health_settings.host,
            port=health_settings.port,
            path=health_settings.path,
        )
        await self._health_server.start()
        logger.success(
            "Health check server started",
            host=health_settings.host,
            port=health_settings.port,
            path=health_settings.path,
        )

    def update_last_tick_timestamp(self, timestamp: datetime) -> None:
        """
        Update the last tick timestamp for health monitoring.

        This should be called by the producer when a new tick is received.

        Args:
            timestamp: The timestamp of the received tick.
        """
        self._last_tick_timestamp = timestamp

    async def run(self) -> None:
        """
        Run the complete Trade Pipeline.

        Initializes all components, runs the data ingestion pipeline,
        and handles graceful shutdown on SIGINT/SIGTERM signals.

        Guarantees:
        - All queued ticks are drained and flushed to database on shutdown
        - Graceful disconnection from IBKR and database
        - Comprehensive statistics logging
        """
        logger.info("=" * 60)
        logger.info("Trade Pipeline Starting")
        logger.info("=" * 60)

        # Record startup time for uptime calculation
        self._startup_time = datetime.now(timezone.utc)

        # Setup signal handlers (sync call, before any async operations)
        self._setup_signal_handlers()

        try:
            # Initialize all components
            await self._initialize_components()

            # Start health check server if enabled
            if self._settings.health.enabled:
                await self._start_health_server()

            # Start the watchdog heartbeat background task
            self._heartbeat_task = asyncio.create_task(
                self._heartbeat_task(),
                name="watchdog_heartbeat",
            )

            # Signal to systemd that we're ready to serve
            self._watchdog.notify_ready()

            # Run the pipeline
            await self._run_pipeline()

        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
            self._shutdown_event.set()
        except Exception as e:
            logger.exception(f"Pipeline error: {e}")
            raise
        finally:
            # Notify systemd that we're stopping
            self._watchdog.notify_stopping()

            # Stop health check server
            if self._health_server is not None:
                await self._health_server.stop()
                logger.debug("Health check server stopped")

            # Cancel the heartbeat task
            if self._heartbeat_task is not None:
                self._heartbeat_task.cancel()
                try:
                    await self._heartbeat_task
                except asyncio.CancelledError:
                    pass
                logger.debug("Heartbeat task stopped")

            # Perform graceful shutdown with queue draining
            await self._shutdown_with_timeout()

            # Log final statistics
            self._log_statistics()

            logger.info("=" * 60)
            logger.info("Trade Pipeline Stopped")
            logger.info("=" * 60)

    def _log_statistics(self) -> None:
        """Log final pipeline statistics."""
        logger.info("-" * 40)
        logger.info("FINAL STATISTICS")
        logger.info("-" * 40)

        if self._producer is not None:
            logger.info(
                "Producer statistics",
                total_ticks_received=self._producer.tick_count,
            )

        if self._consumer is not None:
            logger.info(
                "Consumer statistics",
                total_ticks_inserted=self._consumer.total_inserted,
                total_batches=self._consumer.total_batches,
            )

        if self._queue is not None:
            remaining = self._queue.qsize()
            if remaining > 0:
                logger.warning(
                    "Queue statistics - DATA MAY BE LOST",
                    remaining_in_queue=remaining,
                )
            else:
                logger.info(
                    "Queue statistics",
                    remaining_in_queue=remaining,
                    status="fully_drained",
                )


def get_symbols_from_env() -> list[str]:
    """
    Get symbols from environment variable.

    Looks for TRADING_SYMBOLS environment variable (comma-separated).
    Falls back to DEFAULT_SYMBOLS if not set.

    Returns:
        List of trading symbols.
    """
    import os

    symbols_env = os.environ.get("TRADING_SYMBOLS", "")
    if symbols_env:
        symbols = [s.strip().upper() for s in symbols_env.split(",") if s.strip()]
        if symbols:
            return symbols

    return DEFAULT_SYMBOLS


async def main() -> int:
    """
    Main entry point for the Trade Pipeline.

    Returns:
        Exit code (0 for success, 1 for error).
    """
    # Setup logging first
    setup_logging()

    # Get symbols from environment or use defaults
    symbols = get_symbols_from_env()

    # Get settings for configuration
    settings = get_settings()

    logger.info(
        "Starting Trade Pipeline",
        symbols=symbols,
        environment=settings.trading.environment,
        trading_mode=settings.trading.mode,
        paper_trading=settings.trading.paper_trading,
        strategy_window=settings.strategy.window,
        strategy_std_dev=settings.strategy.std_dev,
    )

    # Warn if using SHADOW mode
    if settings.trading.mode == "SHADOW":
        logger.warning(
            "Running in SHADOW mode - using mock broker with simulated execution",
            slippage_bps=settings.trading.mock_slippage_bps,
            latency_seconds=settings.trading.mock_latency_seconds,
        )

    # Create and run the pipeline
    pipeline = TradePipeline(
        symbols=symbols,
        queue_size=10000,
        batch_size=100,
        flush_interval=1.0,
        shutdown_timeout=SHUTDOWN_TIMEOUT,
    )

    try:
        await pipeline.run()
        return 0
    except Exception as e:
        logger.exception(f"Pipeline error: {e}")
        return 1


def run() -> None:
    """
    Synchronous entry point that handles event loop and signals.

    This is the main entry point for running the pipeline from
    the command line or as a module.
    """
    exit_code = 0

    try:
        exit_code = asyncio.run(main())
    except KeyboardInterrupt:
        # This can happen if Ctrl+C is pressed before the async loop starts
        # or in certain edge cases - it's handled gracefully
        logger.info("Interrupted before pipeline fully started")
        exit_code = 0
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        exit_code = 1
    finally:
        sys.exit(exit_code)


if __name__ == "__main__":
    run()

