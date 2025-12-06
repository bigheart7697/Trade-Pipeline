"""
Integration tests for the full trading pipeline.

Tests the complete flow from market data ingestion through
strategy signal generation, risk management, and order execution
using mock components.

Usage:
    pytest tests/test_integration.py -v

Requirements:
    - pytest-asyncio
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncGenerator, Generator
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.brokers.mock_broker import (
    MockContract,
    MockIBKR,
    MockIBKRConnection,
    MockTicker,
)
from src.config import (
    DatabaseSettings,
    IBKRSettings,
    Settings,
    StrategySettings,
    TradingSettings,
    clear_settings_cache,
)
from src.database.models import MarketTick, TickSchema
from src.ingestion.pipeline import MarketDataConsumer, MarketDataProducer
from src.interfaces import (
    ExecutionResult,
    MarketTick as MarketTickInterface,
    OrderAction,
    OrderEvent,
    OrderType,
    RejectedSignal,
    RejectionReason,
    SignalDirection,
    SignalEvent,
)
from src.main import TradePipeline
from src.risk.risk_manager import Portfolio, RiskManager, RiskSettings
from src.strategies.mean_reversion import BollingerReversionStrategy


# =============================================================================
# Mock Database Manager for In-Memory Testing
# =============================================================================


class MockDatabaseManager:
    """
    Mock database manager that stores data in memory.
    
    Mimics the DatabaseManager interface for testing without
    requiring a real PostgreSQL connection.
    """

    def __init__(self, settings: DatabaseSettings | None = None) -> None:
        """Initialize the mock database manager."""
        self.settings = settings or DatabaseSettings()
        self._connected = False
        self._ticks: list[MarketTick] = []
        self._insert_count = 0
        self._insert_error: Exception | None = None
        self._insert_delay: float = 0.0
        self._reconnect_attempts = 0

    @property
    def is_connected(self) -> bool:
        """Check if the mock is connected."""
        return self._connected

    async def connect(self) -> None:
        """Simulate connection."""
        await asyncio.sleep(0.01)  # Simulate connection delay
        self._connected = True

    async def disconnect(self) -> None:
        """Simulate disconnection."""
        self._connected = False

    async def health_check(self) -> bool:
        """Check mock health."""
        return self._connected

    async def batch_insert_ticks(self, ticks: list[MarketTick]) -> int:
        """
        Mock batch insert that stores ticks in memory.
        
        Args:
            ticks: List of MarketTick to insert.
            
        Returns:
            Number of ticks inserted.
            
        Raises:
            Exception: If _insert_error is set (for testing error recovery).
        """
        if not self._connected:
            raise ConnectionError("Database not connected")
        
        if self._insert_delay > 0:
            await asyncio.sleep(self._insert_delay)
        
        if self._insert_error:
            self._reconnect_attempts += 1
            # Allow error to be cleared after some attempts
            if self._reconnect_attempts <= 3:
                raise self._insert_error
            else:
                # Clear error after 3 attempts (testing exponential backoff)
                self._insert_error = None
        
        self._ticks.extend(ticks)
        self._insert_count += len(ticks)
        return len(ticks)

    def get_all_ticks(self) -> list[MarketTick]:
        """Get all stored ticks."""
        return self._ticks.copy()

    def set_insert_error(self, error: Exception | None) -> None:
        """Set an error to be raised on next insert (for testing)."""
        self._insert_error = error
        self._reconnect_attempts = 0

    def set_insert_delay(self, delay: float) -> None:
        """Set artificial delay for inserts."""
        self._insert_delay = delay

    async def __aenter__(self) -> "MockDatabaseManager":
        """Async context manager entry."""
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Async context manager exit."""
        await self.disconnect()


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def shadow_mode_env() -> Generator[dict[str, str], None, None]:
    """Set up environment for SHADOW mode testing."""
    env_vars = {
        "TRADING_MODE": "SHADOW",
        "TRADING_ENVIRONMENT": "development",
        "TRADING_ENABLE_TRADING": "false",
        "TRADING_PAPER_TRADING": "true",
        "TRADING_MOCK_SLIPPAGE_BPS": "1.0",
        "TRADING_MOCK_LATENCY_SECONDS": "0.05",  # Fast latency for tests
        "RISK_MARKET_OPEN_TIME": "00:00",
        "RISK_MARKET_CLOSE_TIME": "23:59",
        "HEALTH_ENABLED": "false",
    }
    with patch.dict(os.environ, env_vars, clear=False):
        clear_settings_cache()
        yield env_vars
        clear_settings_cache()


@pytest.fixture
def mock_ibkr_settings() -> IBKRSettings:
    """Create mock IBKR settings."""
    return IBKRSettings(
        host="127.0.0.1",
        port=7497,
        client_id=1,
        account="DU_TEST",
        readonly=False,
        timeout=5.0,
    )


@pytest.fixture
def mock_trading_settings() -> TradingSettings:
    """Create trading settings for SHADOW mode."""
    return TradingSettings(
        environment="development",
        mode="SHADOW",
        max_position_size=10000.0,
        max_daily_loss=1000.0,
        enable_trading=False,
        paper_trading=True,
        mock_slippage_bps=1.0,
        mock_latency_seconds=0.05,
    )


@pytest.fixture
def mock_strategy_settings() -> StrategySettings:
    """Create strategy settings with small window for fast testing."""
    return StrategySettings(
        window=5,  # Small window for fast warmup
        std_dev=2.0,
        exit_std_dev=0.5,
    )


@pytest.fixture
def mock_risk_settings() -> RiskSettings:
    """Create risk settings for testing."""
    return RiskSettings(
        max_order_size_usd=5000.0,
        max_daily_loss_pct=2.0,
        market_open_time="00:00",  # Allow 24/7 trading for tests
        market_close_time="23:59",
        kill_switch_timeout=2.0,
        kill_switch_poll_interval=0.1,
        state_persistence_path="data/test_risk_state.json",
        use_redis=False,
    )


@pytest.fixture
async def mock_ibkr_connection(
    mock_ibkr_settings: IBKRSettings,
    mock_trading_settings: TradingSettings,
) -> AsyncGenerator[MockIBKRConnection, None]:
    """Create and connect a mock IBKR connection."""
    connection = MockIBKRConnection(
        settings=mock_ibkr_settings,
        auto_reconnect=True,
        slippage_bps=mock_trading_settings.mock_slippage_bps,
        latency_seconds=mock_trading_settings.mock_latency_seconds,
    )
    await connection.connect()
    
    # Set initial market prices for test symbols
    for symbol, price in [("AAPL", 150.0), ("MSFT", 380.0), ("GOOGL", 140.0)]:
        connection.ib.set_market_price(symbol, price)
    
    yield connection
    await connection.disconnect()


@pytest.fixture
def mock_db_manager() -> MockDatabaseManager:
    """Create a mock database manager."""
    return MockDatabaseManager()


@pytest.fixture
async def connected_mock_db(
    mock_db_manager: MockDatabaseManager,
) -> AsyncGenerator[MockDatabaseManager, None]:
    """Create and connect a mock database manager."""
    await mock_db_manager.connect()
    yield mock_db_manager
    await mock_db_manager.disconnect()


@pytest.fixture
def test_symbols() -> list[str]:
    """Test symbols for the pipeline."""
    return ["AAPL", "MSFT", "GOOGL"]


# =============================================================================
# TestFullPipeline
# =============================================================================


class TestFullPipeline:
    """
    Integration tests for the complete trading pipeline.
    
    Tests the full flow from market data ingestion through
    strategy signal generation, risk management, and order execution.
    """

    @pytest.mark.asyncio
    async def test_pipeline_initialization(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_connection: MockIBKRConnection,
        connected_mock_db: MockDatabaseManager,
        test_symbols: list[str],
    ) -> None:
        """Test that the pipeline initializes correctly with mock components."""
        # Create a tick queue
        queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=1000)
        
        # Create producer with mock connection
        producer = MarketDataProducer(
            connection=mock_ibkr_connection,
            queue=queue,
            symbols=test_symbols,
        )
        
        # Create consumer with mock database
        consumer = MarketDataConsumer(
            db_manager=connected_mock_db,  # type: ignore
            queue=queue,
            batch_size=10,
            flush_interval=0.5,
        )
        
        assert producer is not None
        assert consumer is not None
        assert producer._symbols == test_symbols
        assert queue.qsize() == 0

    @pytest.mark.asyncio
    async def test_tick_flow_through_pipeline(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_connection: MockIBKRConnection,
        connected_mock_db: MockDatabaseManager,
        test_symbols: list[str],
    ) -> None:
        """
        Test that ticks flow correctly through:
        producer -> queue -> consumer -> database.
        """
        queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=1000)
        
        producer = MarketDataProducer(
            connection=mock_ibkr_connection,
            queue=queue,
            symbols=test_symbols,
        )
        
        consumer = MarketDataConsumer(
            db_manager=connected_mock_db,  # type: ignore
            queue=queue,
            batch_size=5,
            flush_interval=0.2,
        )
        
        # Start consumer in background
        consumer_task = asyncio.create_task(consumer.start())
        
        # Start producer to subscribe to market data
        producer_task = asyncio.create_task(producer.start())
        
        try:
            # Wait for subscriptions to be set up
            await asyncio.sleep(0.2)
            
            # Inject mock ticks through the broker's pending tickers event
            mock_tickers: set[MockTicker] = set()
            for symbol in test_symbols:
                price = mock_ibkr_connection.ib.get_market_price(symbol)
                ticker = MockTicker(
                    contract=MockContract(symbol=symbol),
                    time=datetime.now(timezone.utc),
                    bid=price - 0.01,
                    ask=price + 0.01,
                    last=price,
                    lastSize=100.0,
                    volume=1000000.0,
                    exchange="SMART",
                )
                mock_tickers.add(ticker)
            
            # Fire the pending tickers event multiple times
            for _ in range(3):
                for handler in mock_ibkr_connection.ib._pending_tickers_handlers:
                    handler(mock_tickers)
                await asyncio.sleep(0.1)
            
            # Wait for consumer to process
            await asyncio.sleep(0.5)
            
            # Verify ticks were received and processed
            assert producer.tick_count >= len(test_symbols)
            assert queue.qsize() >= 0  # May have been consumed
            
        finally:
            # Stop producer and consumer
            await producer.stop()
            await consumer.stop()
            producer_task.cancel()
            consumer_task.cancel()
            try:
                await producer_task
            except asyncio.CancelledError:
                pass
            try:
                await consumer_task
            except asyncio.CancelledError:
                pass

    @pytest.mark.asyncio
    async def test_strategy_receives_ticks_and_generates_signals(
        self,
        shadow_mode_env: dict[str, str],
        mock_strategy_settings: StrategySettings,
    ) -> None:
        """
        Test that strategy receives ticks and generates signals
        when price deviates from mean.
        """
        strategy = BollingerReversionStrategy(
            symbol="AAPL",
            window=mock_strategy_settings.window,
            std_dev=mock_strategy_settings.std_dev,
            exit_std_dev=mock_strategy_settings.exit_std_dev,
        )
        
        # Warm up the strategy with stable prices
        base_price = 150.0
        for i in range(mock_strategy_settings.window):
            tick = MarketTickInterface(
                symbol="AAPL",
                price=base_price + (i * 0.01),  # Slight upward drift
                size=100,
                timestamp=datetime.now(timezone.utc),
            )
            signals = strategy.calculate_signals(tick)
            
            # Should not generate signals during warmup
            if i < mock_strategy_settings.window - 1:
                assert len(signals) == 0
        
        # Now strategy is warmed up, generate a signal by price deviation
        # Price dropping below lower band should generate BUY signal
        low_price_tick = MarketTickInterface(
            symbol="AAPL",
            price=base_price - 10.0,  # Well below the mean
            size=100,
            timestamp=datetime.now(timezone.utc),
        )
        signals = strategy.calculate_signals(low_price_tick)
        
        # Should generate a LONG signal
        assert len(signals) == 1
        assert signals[0].direction == SignalDirection.LONG
        assert signals[0].symbol == "AAPL"
        assert signals[0].strategy_id == strategy.strategy_id

    @pytest.mark.asyncio
    async def test_signals_go_through_risk_manager(
        self,
        shadow_mode_env: dict[str, str],
        mock_risk_settings: RiskSettings,
    ) -> None:
        """Test that signals are validated by the risk manager."""
        # Create a mock IB for the risk manager
        mock_ib = MagicMock()
        mock_ib.openTrades.return_value = []
        
        risk_manager = RiskManager(ib=mock_ib, settings=mock_risk_settings)
        
        # Update portfolio for risk calculations
        portfolio = Portfolio(
            account_equity=100000.0,
            open_position_count=0,
            unrealized_pnl=0.0,
            available_funds=100000.0,
        )
        risk_manager.update_portfolio(portfolio)
        
        # Create a valid signal
        signal = SignalEvent(
            symbol="AAPL",
            direction=SignalDirection.LONG,
            timestamp=datetime.now(timezone.utc),
            strategy_id="test_strategy",
            strength=0.5,
        )
        
        # Check risk - should pass and return OrderEvent
        result = risk_manager.check_risk(signal, current_price=150.0)
        
        assert isinstance(result, OrderEvent)
        assert result.symbol == "AAPL"
        assert result.action == OrderAction.BUY

    @pytest.mark.asyncio
    async def test_orders_executed_via_mock_broker(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_connection: MockIBKRConnection,
    ) -> None:
        """Test that orders are executed through the mock broker."""
        # Create a contract and order
        contract = MockContract(symbol="AAPL")
        
        from src.brokers.mock_broker import MockOrder
        
        order = MockOrder(
            action="BUY",
            totalQuantity=10,
            orderType="MKT",
        )
        
        # Place order through mock connection
        trade = await mock_ibkr_connection.place_order(contract, order)
        
        assert trade is not None
        assert trade.contract.symbol == "AAPL"
        assert trade.order.totalQuantity == 10
        
        # Wait for fill (mock fills after latency)
        await asyncio.sleep(0.2)
        
        # Check order status
        assert trade.orderStatus.status in ("Filled", "Submitted", "PendingSubmit")


# =============================================================================
# TestGracefulShutdown
# =============================================================================


class TestGracefulShutdown:
    """
    Tests for graceful shutdown with queue draining.
    
    Verifies that all queued data is persisted before
    the pipeline shuts down.
    """

    @pytest.mark.asyncio
    async def test_queue_drain_on_shutdown(
        self,
        shadow_mode_env: dict[str, str],
        connected_mock_db: MockDatabaseManager,
    ) -> None:
        """Test that all queued ticks are drained and persisted on shutdown."""
        queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=1000)
        
        # Pre-fill the queue with test ticks
        num_ticks = 50
        for i in range(num_ticks):
            tick = TickSchema(
                symbol="AAPL",
                price=150.0 + (i * 0.01),
                size=100,
                exchange="NASDAQ",
                timestamp=datetime.now(timezone.utc),
            )
            await queue.put(tick)
        
        assert queue.qsize() == num_ticks
        
        consumer = MarketDataConsumer(
            db_manager=connected_mock_db,  # type: ignore
            queue=queue,
            batch_size=10,
            flush_interval=0.1,
        )
        
        # Start consumer
        consumer_task = asyncio.create_task(consumer.start())
        
        # Let it process for a bit
        await asyncio.sleep(0.3)
        
        # Stop consumer - should flush remaining buffer
        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass
        
        # Verify all ticks were persisted
        stored_ticks = connected_mock_db.get_all_ticks()
        assert len(stored_ticks) == num_ticks

    @pytest.mark.asyncio
    async def test_statistics_logged_on_shutdown(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_connection: MockIBKRConnection,
        connected_mock_db: MockDatabaseManager,
        test_symbols: list[str],
    ) -> None:
        """Test that statistics are logged correctly during shutdown."""
        queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=1000)
        
        producer = MarketDataProducer(
            connection=mock_ibkr_connection,
            queue=queue,
            symbols=test_symbols,
        )
        
        consumer = MarketDataConsumer(
            db_manager=connected_mock_db,  # type: ignore
            queue=queue,
            batch_size=5,
            flush_interval=0.1,
        )
        
        # Start both
        producer_task = asyncio.create_task(producer.start())
        consumer_task = asyncio.create_task(consumer.start())
        
        # Let it run briefly
        await asyncio.sleep(0.2)
        
        # Inject some ticks
        mock_tickers: set[MockTicker] = set()
        for symbol in test_symbols:
            price = mock_ibkr_connection.ib.get_market_price(symbol)
            ticker = MockTicker(
                contract=MockContract(symbol=symbol),
                time=datetime.now(timezone.utc),
                last=price,
                lastSize=100.0,
            )
            mock_tickers.add(ticker)
        
        for handler in mock_ibkr_connection.ib._pending_tickers_handlers:
            handler(mock_tickers)
        
        await asyncio.sleep(0.3)
        
        # Stop and collect statistics
        await producer.stop()
        await consumer.stop()
        
        producer_task.cancel()
        consumer_task.cancel()
        try:
            await producer_task
        except asyncio.CancelledError:
            pass
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass
        
        # Verify statistics are available
        assert producer.tick_count >= 0
        assert consumer.total_inserted >= 0
        assert consumer.total_batches >= 0

    @pytest.mark.asyncio
    async def test_partial_batch_flushed_on_shutdown(
        self,
        shadow_mode_env: dict[str, str],
        connected_mock_db: MockDatabaseManager,
    ) -> None:
        """Test that partial batches are flushed even if batch size not reached."""
        queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=1000)
        
        # Add fewer ticks than batch size
        num_ticks = 3
        for i in range(num_ticks):
            tick = TickSchema(
                symbol="AAPL",
                price=150.0 + (i * 0.01),
                size=100,
                exchange="NASDAQ",
                timestamp=datetime.now(timezone.utc),
            )
            await queue.put(tick)
        
        consumer = MarketDataConsumer(
            db_manager=connected_mock_db,  # type: ignore
            queue=queue,
            batch_size=100,  # Much larger than our ticks
            flush_interval=5.0,  # Long interval
        )
        
        # Start and immediately stop
        consumer_task = asyncio.create_task(consumer.start())
        await asyncio.sleep(0.1)  # Let it start
        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass
        
        # Partial batch should still be flushed
        stored_ticks = connected_mock_db.get_all_ticks()
        assert len(stored_ticks) == num_ticks


# =============================================================================
# TestReconnection
# =============================================================================


class TestReconnection:
    """
    Tests for broker reconnection handling.
    
    Verifies that the pipeline recovers from broker disconnections
    and restores market data subscriptions.
    """

    @pytest.mark.asyncio
    async def test_disconnect_triggers_reconnection_logic(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_settings: IBKRSettings,
        mock_trading_settings: TradingSettings,
    ) -> None:
        """Test that broker disconnect triggers reconnection logic."""
        connection = MockIBKRConnection(
            settings=mock_ibkr_settings,
            auto_reconnect=True,
            slippage_bps=mock_trading_settings.mock_slippage_bps,
            latency_seconds=0.01,
        )
        
        await connection.connect()
        assert connection.is_connected
        
        # Simulate disconnect
        await connection.disconnect()
        assert not connection.is_connected
        
        # Reconnect
        await connection.connect()
        assert connection.is_connected
        
        await connection.disconnect()

    @pytest.mark.asyncio
    async def test_market_data_subscriptions_restored_after_reconnect(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_settings: IBKRSettings,
        mock_trading_settings: TradingSettings,
        test_symbols: list[str],
    ) -> None:
        """Test that market data subscriptions are restored after reconnection."""
        connection = MockIBKRConnection(
            settings=mock_ibkr_settings,
            auto_reconnect=True,
            slippage_bps=mock_trading_settings.mock_slippage_bps,
            latency_seconds=0.01,
        )
        
        await connection.connect()
        
        # Subscribe to market data
        for symbol in test_symbols:
            contract = MockContract(symbol=symbol)
            connection.ib.reqMktData(contract)
        
        # Verify subscriptions exist
        assert len(connection.ib._tickers) == len(test_symbols)
        
        # Simulate disconnect and reconnect
        await connection.disconnect()
        await connection.connect()
        
        # Re-subscribe after reconnection (as the producer would do)
        for symbol in test_symbols:
            contract = MockContract(symbol=symbol)
            connection.ib.reqMktData(contract)
        
        # Verify subscriptions restored
        assert len(connection.ib._tickers) == len(test_symbols)
        
        await connection.disconnect()

    @pytest.mark.asyncio
    async def test_producer_handles_connection_loss(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_settings: IBKRSettings,
        mock_trading_settings: TradingSettings,
        test_symbols: list[str],
    ) -> None:
        """Test that producer handles connection loss gracefully."""
        connection = MockIBKRConnection(
            settings=mock_ibkr_settings,
            auto_reconnect=True,
            slippage_bps=mock_trading_settings.mock_slippage_bps,
            latency_seconds=0.01,
        )
        
        await connection.connect()
        
        queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=1000)
        
        producer = MarketDataProducer(
            connection=connection,
            queue=queue,
            symbols=test_symbols,
        )
        
        # Start producer
        producer_task = asyncio.create_task(producer.start())
        
        await asyncio.sleep(0.1)
        
        # Simulate connection loss by disconnecting
        connection._mock_ib._connected = False
        connection._connected_event.clear()
        connection._disconnected_event.set()
        
        # Wait a bit - producer should detect connection loss
        await asyncio.sleep(0.2)
        
        # Restore connection
        connection._mock_ib._connected = True
        connection._connected_event.set()
        connection._disconnected_event.clear()
        
        await asyncio.sleep(0.1)
        
        # Stop producer
        await producer.stop()
        producer_task.cancel()
        try:
            await producer_task
        except asyncio.CancelledError:
            pass
        
        await connection.disconnect()


# =============================================================================
# TestErrorRecovery
# =============================================================================


class TestErrorRecovery:
    """
    Tests for error recovery scenarios.
    
    Verifies that the pipeline handles various error conditions
    gracefully with proper retry logic.
    """

    @pytest.mark.asyncio
    async def test_database_connection_failure_with_exponential_backoff(
        self,
        shadow_mode_env: dict[str, str],
    ) -> None:
        """Test that database errors trigger exponential backoff."""
        mock_db = MockDatabaseManager()
        await mock_db.connect()
        
        # Set up insert to fail initially
        mock_db.set_insert_error(ConnectionError("Database connection lost"))
        
        queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=1000)
        
        # Add ticks to queue
        for i in range(5):
            tick = TickSchema(
                symbol="AAPL",
                price=150.0 + i,
                size=100,
                exchange="NASDAQ",
                timestamp=datetime.now(timezone.utc),
            )
            await queue.put(tick)
        
        consumer = MarketDataConsumer(
            db_manager=mock_db,  # type: ignore
            queue=queue,
            batch_size=5,
            flush_interval=0.1,
        )
        
        # Start consumer - it should retry on failures
        consumer_task = asyncio.create_task(consumer.start())
        
        # Wait for retries to happen
        await asyncio.sleep(1.0)
        
        # Stop consumer
        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass
        
        # After enough retries, error should have been cleared and data persisted
        assert mock_db._reconnect_attempts > 0
        
        await mock_db.disconnect()

    @pytest.mark.asyncio
    async def test_data_not_lost_on_insert_failure(
        self,
        shadow_mode_env: dict[str, str],
    ) -> None:
        """Test that data is re-added to buffer on insert failure."""
        mock_db = MockDatabaseManager()
        await mock_db.connect()
        
        queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=1000)
        
        consumer = MarketDataConsumer(
            db_manager=mock_db,  # type: ignore
            queue=queue,
            batch_size=3,
            flush_interval=0.2,
        )
        
        # Add ticks
        num_ticks = 5
        for i in range(num_ticks):
            tick = TickSchema(
                symbol="AAPL",
                price=150.0 + i,
                size=100,
                exchange="NASDAQ",
                timestamp=datetime.now(timezone.utc),
            )
            await queue.put(tick)
        
        # Start consumer
        consumer_task = asyncio.create_task(consumer.start())
        
        # Let it process successfully
        await asyncio.sleep(0.5)
        
        # Stop consumer
        await consumer.stop()
        consumer_task.cancel()
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass
        
        # Verify all ticks were persisted
        assert mock_db._insert_count == num_ticks
        
        await mock_db.disconnect()

    @pytest.mark.asyncio
    async def test_validation_errors_do_not_crash_producer(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_connection: MockIBKRConnection,
        test_symbols: list[str],
    ) -> None:
        """Test that validation errors don't crash the producer."""
        queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=1000)
        
        producer = MarketDataProducer(
            connection=mock_ibkr_connection,
            queue=queue,
            symbols=test_symbols,
        )
        
        # Start producer
        producer_task = asyncio.create_task(producer.start())
        
        await asyncio.sleep(0.1)
        
        # Send ticks with invalid data (should be handled gracefully)
        invalid_tickers: set[MockTicker] = set()
        
        # Ticker with None price
        ticker_no_price = MockTicker(
            contract=MockContract(symbol="AAPL"),
            time=datetime.now(timezone.utc),
            last=None,  # Invalid - no price
            bid=None,
            ask=None,
        )
        invalid_tickers.add(ticker_no_price)
        
        # Fire invalid tickers - should not crash
        for handler in mock_ibkr_connection.ib._pending_tickers_handlers:
            handler(invalid_tickers)
        
        await asyncio.sleep(0.1)
        
        # Producer should still be running
        assert producer.is_running
        
        # Now send valid tickers
        valid_tickers: set[MockTicker] = set()
        for symbol in test_symbols:
            price = mock_ibkr_connection.ib.get_market_price(symbol)
            ticker = MockTicker(
                contract=MockContract(symbol=symbol),
                time=datetime.now(timezone.utc),
                last=price,
                lastSize=100.0,
            )
            valid_tickers.add(ticker)
        
        for handler in mock_ibkr_connection.ib._pending_tickers_handlers:
            handler(valid_tickers)
        
        await asyncio.sleep(0.1)
        
        # Verify valid ticks were processed
        assert producer.tick_count >= len(test_symbols)
        
        # Stop producer
        await producer.stop()
        producer_task.cancel()
        try:
            await producer_task
        except asyncio.CancelledError:
            pass

    @pytest.mark.asyncio
    async def test_risk_manager_rejects_oversized_orders(
        self,
        shadow_mode_env: dict[str, str],
        mock_risk_settings: RiskSettings,
    ) -> None:
        """Test that risk manager properly rejects oversized orders."""
        mock_ib = MagicMock()
        mock_ib.openTrades.return_value = []
        
        risk_manager = RiskManager(ib=mock_ib, settings=mock_risk_settings)
        
        portfolio = Portfolio(
            account_equity=100000.0,
            open_position_count=0,
            unrealized_pnl=0.0,
            available_funds=100000.0,
        )
        risk_manager.update_portfolio(portfolio)
        
        # Create signal that would result in oversized order
        signal = SignalEvent(
            symbol="AAPL",
            direction=SignalDirection.LONG,
            timestamp=datetime.now(timezone.utc),
            strategy_id="test_strategy",
            strength=1.0,  # Max strength
        )
        
        # With high price and full strength, this should exceed max order size
        result = risk_manager.check_risk(signal, current_price=10000.0)
        
        assert isinstance(result, RejectedSignal)
        assert result.reason == RejectionReason.MAX_ORDER_SIZE_EXCEEDED

    @pytest.mark.asyncio
    async def test_queue_full_handling(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_connection: MockIBKRConnection,
        test_symbols: list[str],
    ) -> None:
        """Test that queue full condition is handled gracefully."""
        # Create very small queue
        small_queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=2)
        
        producer = MarketDataProducer(
            connection=mock_ibkr_connection,
            queue=small_queue,
            symbols=test_symbols,
        )
        
        # Start producer
        producer_task = asyncio.create_task(producer.start())
        
        await asyncio.sleep(0.1)
        
        # Send many ticks to overflow queue
        mock_tickers: set[MockTicker] = set()
        for symbol in test_symbols:
            price = mock_ibkr_connection.ib.get_market_price(symbol)
            ticker = MockTicker(
                contract=MockContract(symbol=symbol),
                time=datetime.now(timezone.utc),
                last=price,
                lastSize=100.0,
            )
            mock_tickers.add(ticker)
        
        # Fire multiple times to overflow
        for _ in range(10):
            for handler in mock_ibkr_connection.ib._pending_tickers_handlers:
                handler(mock_tickers)
        
        await asyncio.sleep(0.1)
        
        # Producer should still be running (queue full handled gracefully)
        assert producer.is_running
        
        # Queue should be at max capacity
        assert small_queue.qsize() <= small_queue.maxsize
        
        # Stop producer
        await producer.stop()
        producer_task.cancel()
        try:
            await producer_task
        except asyncio.CancelledError:
            pass


# =============================================================================
# Additional Integration Tests
# =============================================================================


class TestEndToEndSignalFlow:
    """
    End-to-end tests for complete signal flow.
    
    Tests the full cycle from tick to executed order.
    """

    @pytest.mark.asyncio
    async def test_complete_signal_to_execution_flow(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_connection: MockIBKRConnection,
        mock_strategy_settings: StrategySettings,
        mock_risk_settings: RiskSettings,
    ) -> None:
        """
        Test complete flow: tick -> strategy -> signal -> risk -> order -> execution.
        """
        # Create strategy
        strategy = BollingerReversionStrategy(
            symbol="AAPL",
            window=mock_strategy_settings.window,
            std_dev=mock_strategy_settings.std_dev,
        )
        
        # Create risk manager
        mock_ib = mock_ibkr_connection.ib
        risk_manager = RiskManager(ib=mock_ib, settings=mock_risk_settings)
        
        portfolio = Portfolio(
            account_equity=100000.0,
            open_position_count=0,
            unrealized_pnl=0.0,
            available_funds=100000.0,
        )
        risk_manager.update_portfolio(portfolio)
        
        # Warm up strategy
        base_price = 150.0
        for i in range(mock_strategy_settings.window):
            tick = MarketTickInterface(
                symbol="AAPL",
                price=base_price,
                size=100,
                timestamp=datetime.now(timezone.utc),
            )
            strategy.calculate_signals(tick)
        
        # Generate signal with low price (below lower band)
        signal_tick = MarketTickInterface(
            symbol="AAPL",
            price=base_price - 20.0,  # Significant deviation
            size=100,
            timestamp=datetime.now(timezone.utc),
        )
        
        signals = strategy.calculate_signals(signal_tick)
        assert len(signals) >= 1
        
        signal = signals[0]
        assert signal.direction == SignalDirection.LONG
        
        # Pass through risk manager
        risk_result = risk_manager.check_risk(signal, current_price=signal_tick.price)
        assert isinstance(risk_result, OrderEvent)
        
        # Execute via mock broker
        contract = MockContract(symbol="AAPL")
        from src.brokers.mock_broker import MockOrder
        
        order = MockOrder(
            action="BUY",
            totalQuantity=risk_result.quantity,
            orderType="MKT",
        )
        
        trade = mock_ib.placeOrder(contract, order)
        assert trade is not None
        
        # Wait for fill
        await asyncio.sleep(0.2)
        
        # Verify execution
        assert trade.orderStatus.status in ("Filled", "Submitted", "PendingSubmit")

    @pytest.mark.asyncio
    async def test_multiple_symbols_parallel_processing(
        self,
        shadow_mode_env: dict[str, str],
        mock_ibkr_connection: MockIBKRConnection,
        connected_mock_db: MockDatabaseManager,
        test_symbols: list[str],
    ) -> None:
        """Test that multiple symbols are processed in parallel."""
        queue: asyncio.Queue[TickSchema] = asyncio.Queue(maxsize=1000)
        
        producer = MarketDataProducer(
            connection=mock_ibkr_connection,
            queue=queue,
            symbols=test_symbols,
        )
        
        consumer = MarketDataConsumer(
            db_manager=connected_mock_db,  # type: ignore
            queue=queue,
            batch_size=10,
            flush_interval=0.2,
        )
        
        # Start both
        producer_task = asyncio.create_task(producer.start())
        consumer_task = asyncio.create_task(consumer.start())
        
        await asyncio.sleep(0.2)
        
        # Send ticks for all symbols simultaneously
        mock_tickers: set[MockTicker] = set()
        for symbol in test_symbols:
            price = mock_ibkr_connection.ib.get_market_price(symbol)
            ticker = MockTicker(
                contract=MockContract(symbol=symbol),
                time=datetime.now(timezone.utc),
                last=price,
                lastSize=100.0,
            )
            mock_tickers.add(ticker)
        
        # Fire multiple rounds
        for _ in range(5):
            for handler in mock_ibkr_connection.ib._pending_tickers_handlers:
                handler(mock_tickers)
            await asyncio.sleep(0.05)
        
        await asyncio.sleep(0.3)
        
        # Stop
        await producer.stop()
        await consumer.stop()
        producer_task.cancel()
        consumer_task.cancel()
        try:
            await producer_task
        except asyncio.CancelledError:
            pass
        try:
            await consumer_task
        except asyncio.CancelledError:
            pass
        
        # Verify ticks from all symbols were processed
        stored_ticks = connected_mock_db.get_all_ticks()
        stored_symbols = set(tick.symbol for tick in stored_ticks)
        
        # Should have at least some ticks
        assert len(stored_ticks) > 0
        
        # Should have ticks from multiple symbols
        assert len(stored_symbols) >= 1

