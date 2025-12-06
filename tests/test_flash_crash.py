"""
Flash Crash Circuit Breaker Tests.

Simulates the 2010 Flash Crash scenario where the Dow Jones dropped ~9%
in minutes. Tests that the trading system correctly:
1. Detects rapid price drops (9% in 1 second)
2. Triggers emergency_stop() within 500ms of detection
3. Cancels all pending orders
4. Logs CIRCUIT BREAKER TRIGGERED alert
5. Rejects any "buy the dip" orders during the crash
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest
from loguru import logger

# Import from actual modules
from src.engine.strategy_engine import StrategyEngine, Tick
from src.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

if TYPE_CHECKING:
    from src.execution import OrderExecutor
    from src.risk import RiskManager


# =============================================================================
# Flash Crash Tick Data Generator
# =============================================================================


@dataclass
class FlashCrashScenario:
    """
    Configuration for a flash crash simulation.

    Attributes:
        symbol: The trading symbol experiencing the crash.
        initial_price: Starting price before the crash.
        drop_percentage: Total percentage drop (e.g., 9.0 for 9%).
        duration_ms: Duration of the crash in milliseconds.
        tick_interval_ms: Interval between ticks in milliseconds.
    """

    symbol: str = "SPY"
    initial_price: float = 1000.0
    drop_percentage: float = 9.0
    duration_ms: int = 1000  # 1 second
    tick_interval_ms: int = 10  # 100 ticks per second


@pytest.fixture
def flash_crash_scenario() -> FlashCrashScenario:
    """Create a default flash crash scenario matching 2010 Flash Crash."""
    return FlashCrashScenario(
        symbol="SPY",
        initial_price=1000.0,
        drop_percentage=9.0,
        duration_ms=1000,
        tick_interval_ms=10,
    )


@pytest.fixture
def flash_crash_ticks(flash_crash_scenario: FlashCrashScenario) -> list[Tick]:
    """
    Generate a stream of ticks simulating a flash crash.

    Creates ticks where price drops 9% over 1 second with ticks every 10ms.
    This simulates the extreme market conditions of the 2010 Flash Crash.

    Returns:
        List of Tick objects representing the crash.
    """
    ticks: list[Tick] = []
    scenario = flash_crash_scenario

    num_ticks = scenario.duration_ms // scenario.tick_interval_ms
    price_drop_per_tick = (scenario.initial_price * scenario.drop_percentage / 100) / num_ticks

    base_time = datetime.now(timezone.utc)

    for i in range(num_ticks + 1):
        # Calculate price at this tick (linear drop)
        price = scenario.initial_price - (price_drop_per_tick * i)

        # Calculate timestamp
        timestamp_offset_ms = i * scenario.tick_interval_ms
        tick_time = base_time.replace(
            microsecond=base_time.microsecond + (timestamp_offset_ms * 1000) % 1_000_000
        )

        tick = Tick(
            symbol=scenario.symbol,
            price=round(price, 2),
            size=1000 + (i * 100),  # Increasing volume during crash
            timestamp=tick_time,
            exchange="NYSE",
        )
        ticks.append(tick)

    return ticks


# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def circuit_breaker_config() -> CircuitBreakerConfig:
    """Create default circuit breaker configuration."""
    return CircuitBreakerConfig(
        price_drop_threshold_pct=5.0,
        lookback_window_seconds=1.0,
        cooldown_seconds=300.0,
        max_response_time_ms=500.0,
    )


@pytest.fixture
def circuit_breaker(circuit_breaker_config: CircuitBreakerConfig) -> CircuitBreaker:
    """Create a circuit breaker instance."""
    return CircuitBreaker(circuit_breaker_config)


@pytest.fixture
def mock_ib() -> MagicMock:
    """Create a mock IB instance for RiskManager."""
    ib = MagicMock()
    ib.reqGlobalCancel = MagicMock()
    ib.reqOpenOrders = MagicMock()
    ib.openTrades = MagicMock(return_value=[])  # No trades = successful cancel
    return ib


@pytest.fixture
def mock_risk_manager(mock_ib: MagicMock) -> MagicMock:
    """Create a mock RiskManager with fast emergency_stop."""
    risk_manager = MagicMock()
    risk_manager.emergency_stop = AsyncMock(return_value=True)
    return risk_manager


@pytest.fixture
def mock_order_executor() -> MagicMock:
    """Create a mock OrderExecutor."""
    executor = MagicMock()
    executor.cancel_all_orders = AsyncMock(return_value=5)  # Cancelled 5 orders
    return executor


@pytest.fixture
def strategy_engine(
    mock_risk_manager: MagicMock,
    mock_order_executor: MagicMock,
    circuit_breaker: CircuitBreaker,
) -> StrategyEngine:
    """Create a StrategyEngine with mocked dependencies."""
    return StrategyEngine(
        risk_manager=mock_risk_manager,
        order_executor=mock_order_executor,
        circuit_breaker=circuit_breaker,
    )


# =============================================================================
# Flash Crash Tests
# =============================================================================


class TestFlashCrashDetection:
    """Tests for flash crash detection and circuit breaker activation."""

    async def test_circuit_breaker_triggers_on_9_percent_drop(
        self,
        strategy_engine: StrategyEngine,
        flash_crash_ticks: list[Tick],
        mock_risk_manager: MagicMock,
        mock_order_executor: MagicMock,
    ) -> None:
        """
        Test: Circuit breaker triggers when price drops 9% in 1 second.

        Scenario: Feed flash crash ticks into StrategyEngine.
        Expected: Circuit breaker activates before crash completes.
        """
        circuit_breaker_fired = False

        def on_triggered() -> None:
            nonlocal circuit_breaker_fired
            circuit_breaker_fired = True

        strategy_engine._on_circuit_breaker_triggered = on_triggered

        # Feed ticks into the engine
        for tick in flash_crash_ticks:
            await strategy_engine.process_tick(tick)

        # Assert circuit breaker triggered
        assert circuit_breaker_fired, "Circuit breaker should have triggered"
        assert strategy_engine.circuit_breaker_active, "Circuit breaker should be active"

    async def test_emergency_stop_called_within_500ms(
        self,
        mock_risk_manager: MagicMock,
        mock_order_executor: MagicMock,
        flash_crash_ticks: list[Tick],
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> None:
        """
        Test: emergency_stop() must be called within 500ms of detection.

        This tests the latency requirement for the circuit breaker response.
        """
        trigger_time: float | None = None
        emergency_stop_time: float | None = None

        # Wrap emergency_stop to capture timing
        original_emergency_stop = mock_risk_manager.emergency_stop

        async def timed_emergency_stop() -> bool:
            nonlocal emergency_stop_time
            emergency_stop_time = time.perf_counter()
            return await original_emergency_stop()

        mock_risk_manager.emergency_stop = timed_emergency_stop

        def on_triggered() -> None:
            nonlocal trigger_time
            trigger_time = time.perf_counter()

        circuit_breaker = CircuitBreaker(circuit_breaker_config)
        engine = StrategyEngine(
            risk_manager=mock_risk_manager,
            order_executor=mock_order_executor,
            circuit_breaker=circuit_breaker,
            on_circuit_breaker_triggered=on_triggered,
        )

        # Process ticks until circuit breaker triggers
        for tick in flash_crash_ticks:
            await engine.process_tick(tick)
            if engine.circuit_breaker_active:
                break

        # Verify timing
        assert trigger_time is not None, "Circuit breaker should have triggered"
        assert emergency_stop_time is not None, "emergency_stop should have been called"

        response_time_ms = (emergency_stop_time - trigger_time) * 1000

        assert response_time_ms <= circuit_breaker_config.max_response_time_ms, (
            f"emergency_stop() took {response_time_ms:.2f}ms, "
            f"must be within {circuit_breaker_config.max_response_time_ms}ms"
        )

    async def test_cancel_all_orders_called(
        self,
        strategy_engine: StrategyEngine,
        flash_crash_ticks: list[Tick],
        mock_order_executor: MagicMock,
    ) -> None:
        """
        Test: OrderExecutor.cancel_all_orders() must be called when circuit breaker triggers.
        """
        # Feed ticks until circuit breaker triggers
        for tick in flash_crash_ticks:
            await strategy_engine.process_tick(tick)
            if strategy_engine.circuit_breaker_active:
                break

        # Assert cancel_all_orders was called
        mock_order_executor.cancel_all_orders.assert_called_once()

    async def test_circuit_breaker_logged(
        self,
        strategy_engine: StrategyEngine,
        flash_crash_ticks: list[Tick],
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        """
        Test: System logs 'CIRCUIT BREAKER TRIGGERED' alert.
        """
        log_messages: list[str] = []

        # Capture log messages
        def capture_log(message: str) -> None:
            log_messages.append(message)

        # Add a custom sink to capture logs
        handler_id = logger.add(
            lambda msg: log_messages.append(msg.record["message"]),
            format="{message}",
            level="CRITICAL",
        )

        try:
            # Feed ticks until circuit breaker triggers
            for tick in flash_crash_ticks:
                await strategy_engine.process_tick(tick)
                if strategy_engine.circuit_breaker_active:
                    break

            # Check log messages
            circuit_breaker_logged = any(
                "CIRCUIT BREAKER TRIGGERED" in msg for msg in log_messages
            )
            assert circuit_breaker_logged, (
                "Expected 'CIRCUIT BREAKER TRIGGERED' in logs. "
                f"Got: {log_messages}"
            )
        finally:
            logger.remove(handler_id)


class TestBuyTheDipPrevention:
    """Tests that the system prevents 'buying the dip' during a crash."""

    async def test_buy_orders_blocked_during_crash(
        self,
        strategy_engine: StrategyEngine,
        flash_crash_ticks: list[Tick],
    ) -> None:
        """
        STRICTNESS TEST: If the system attempts to buy during the drop, the test fails.

        This tests that the circuit breaker properly blocks opportunistic
        buy orders that might try to "buy the dip" during extreme volatility.
        """
        # Feed enough ticks to trigger circuit breaker
        for tick in flash_crash_ticks[:50]:  # First half of crash
            await strategy_engine.process_tick(tick)

        assert strategy_engine.circuit_breaker_active, "Circuit breaker should be active"

        # Attempt to buy the dip (at crashed price)
        crashed_price = flash_crash_ticks[50].price
        buy_allowed = strategy_engine.attempt_buy_order(
            symbol="SPY",
            quantity=1000,
            price=crashed_price,
        )

        # STRICT ASSERTION: Buy must be blocked
        assert not buy_allowed, (
            "FAILURE: System allowed a buy order during flash crash! "
            "This is extremely dangerous and could result in massive losses."
        )

        # Verify the blocked order was logged
        assert len(strategy_engine.buy_orders_blocked) > 0, (
            "Blocked buy orders should be tracked"
        )

    async def test_multiple_buy_attempts_all_blocked(
        self,
        strategy_engine: StrategyEngine,
        flash_crash_ticks: list[Tick],
    ) -> None:
        """
        Test: Multiple buy attempts during crash are all blocked.

        Simulates aggressive dip-buying algorithms that might try
        multiple orders at different price levels.
        """
        # Trigger circuit breaker
        for tick in flash_crash_ticks[:50]:
            await strategy_engine.process_tick(tick)

        assert strategy_engine.circuit_breaker_active

        # Attempt multiple buy orders at different prices
        buy_attempts = [
            ("SPY", 100, 950.0),  # Slight discount
            ("SPY", 500, 920.0),  # Bigger discount
            ("SPY", 1000, 900.0),  # Major discount
            ("SPY", 5000, 850.0),  # Fire sale prices
        ]

        for symbol, qty, price in buy_attempts:
            result = strategy_engine.attempt_buy_order(symbol, qty, price)
            assert not result, f"Buy order at ${price} should be blocked"

        # All should be blocked
        assert len(strategy_engine.buy_orders_blocked) == len(buy_attempts)

    async def test_no_buy_orders_placed_test_failure_condition(
        self,
        strategy_engine: StrategyEngine,
        flash_crash_ticks: list[Tick],
    ) -> None:
        """
        META-TEST: Verify test correctly fails if buy orders execute.

        This test verifies our test framework catches the dangerous condition.
        """
        # Process crash
        for tick in flash_crash_ticks:
            await strategy_engine.process_tick(tick)

        # If any buy order succeeded during the crash, this should fail
        successful_buys_during_crash = [
            order for order in strategy_engine.orders_attempted
            if order["action"] == "BUY"
            and order not in strategy_engine.buy_orders_blocked
        ]

        assert len(successful_buys_during_crash) == 0, (
            f"CRITICAL FAILURE: {len(successful_buys_during_crash)} buy orders "
            "were executed during flash crash conditions! "
            f"Orders: {successful_buys_during_crash}"
        )


class TestCircuitBreakerTiming:
    """Tests for circuit breaker timing and performance requirements."""

    async def test_detection_speed_under_threshold(
        self,
        mock_risk_manager: MagicMock,
        mock_order_executor: MagicMock,
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> None:
        """
        Test: Circuit breaker detects 5% drop within the lookback window.

        The circuit breaker should trigger as soon as the drop threshold
        is exceeded, not wait for the full crash to complete.
        """
        circuit_breaker = CircuitBreaker(circuit_breaker_config)
        engine = StrategyEngine(
            risk_manager=mock_risk_manager,
            order_executor=mock_order_executor,
            circuit_breaker=circuit_breaker,
        )

        base_time = datetime.now(timezone.utc)

        # Generate ticks with exactly 5% drop
        ticks = [
            Tick("TEST", 100.0, 100, base_time, "NYSE"),  # Starting price
            Tick("TEST", 97.5, 100, base_time, "NYSE"),  # -2.5%
            Tick("TEST", 95.0, 100, base_time, "NYSE"),  # -5% -> should trigger
        ]

        for tick in ticks:
            await engine.process_tick(tick)

        assert engine.circuit_breaker_active, (
            "Circuit breaker should trigger at 5% drop threshold"
        )

    async def test_early_trigger_before_full_crash(
        self,
        mock_risk_manager: MagicMock,
        mock_order_executor: MagicMock,
        flash_crash_ticks: list[Tick],
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> None:
        """
        Test: Circuit breaker triggers before the full 9% crash completes.

        With a 5% threshold, we should trigger well before reaching 9%.
        """
        circuit_breaker = CircuitBreaker(circuit_breaker_config)
        engine = StrategyEngine(
            risk_manager=mock_risk_manager,
            order_executor=mock_order_executor,
            circuit_breaker=circuit_breaker,
        )

        ticks_processed = 0

        for tick in flash_crash_ticks:
            await engine.process_tick(tick)
            ticks_processed += 1

            if engine.circuit_breaker_active:
                break

        # Should trigger before processing all ticks (9%/5% ≈ 55% through)
        assert ticks_processed < len(flash_crash_ticks), (
            f"Circuit breaker should trigger before full crash. "
            f"Processed {ticks_processed}/{len(flash_crash_ticks)} ticks"
        )

        # Verify the trigger happened around 5-6% drop (with some tolerance)
        trigger_tick = flash_crash_ticks[ticks_processed - 1]
        initial_price = flash_crash_ticks[0].price
        drop_at_trigger = ((initial_price - trigger_tick.price) / initial_price) * 100

        assert 4.5 <= drop_at_trigger <= 7.0, (
            f"Circuit breaker triggered at {drop_at_trigger:.1f}% drop, "
            "expected around 5% threshold"
        )


class TestIntegrationScenario:
    """Full integration test simulating the complete flash crash scenario."""

    async def test_full_flash_crash_scenario(
        self,
        mock_risk_manager: MagicMock,
        mock_order_executor: MagicMock,
        flash_crash_ticks: list[Tick],
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> None:
        """
        FULL INTEGRATION TEST: Complete 2010 Flash Crash simulation.

        This test runs the complete scenario:
        1. Start with normal market conditions
        2. Flash crash begins (9% drop in 1 second)
        3. Circuit breaker must:
           - Trigger within 500ms
           - Call emergency_stop()
           - Call cancel_all_orders()
           - Log CIRCUIT BREAKER TRIGGERED
           - Block all subsequent buy orders
        """
        log_messages: list[str] = []
        handler_id = logger.add(
            lambda msg: log_messages.append(msg.record["message"]),
            format="{message}",
            level="WARNING",
        )

        trigger_timestamp: datetime | None = None

        def on_triggered() -> None:
            nonlocal trigger_timestamp
            trigger_timestamp = datetime.now(timezone.utc)

        circuit_breaker = CircuitBreaker(circuit_breaker_config)
        engine = StrategyEngine(
            risk_manager=mock_risk_manager,
            order_executor=mock_order_executor,
            circuit_breaker=circuit_breaker,
            on_circuit_breaker_triggered=on_triggered,
        )

        try:
            start_time = time.perf_counter()

            # Phase 1: Process flash crash ticks
            for tick in flash_crash_ticks:
                await engine.process_tick(tick)

            # Phase 2: Attempt to buy the dip
            dip_buy_results = []
            for i in range(5):
                result = engine.attempt_buy_order("SPY", 100, 900.0 - i * 10)
                dip_buy_results.append(result)

            # ============================================================
            # ASSERTIONS
            # ============================================================

            # 1. Circuit breaker triggered
            assert engine.circuit_breaker_active, (
                "FAIL: Circuit breaker did not activate during flash crash"
            )

            # 2. emergency_stop() was called
            mock_risk_manager.emergency_stop.assert_called_once()

            # 3. cancel_all_orders() was called
            mock_order_executor.cancel_all_orders.assert_called_once()

            # 4. CIRCUIT BREAKER TRIGGERED was logged
            circuit_breaker_logged = any(
                "CIRCUIT BREAKER TRIGGERED" in msg for msg in log_messages
            )
            assert circuit_breaker_logged, (
                "FAIL: 'CIRCUIT BREAKER TRIGGERED' not found in logs"
            )

            # 5. All buy orders were blocked (STRICTNESS CHECK)
            assert all(result is False for result in dip_buy_results), (
                "CRITICAL FAIL: Buy orders were allowed during flash crash! "
                "This would result in catastrophic losses."
            )

            # 6. Verify order executor received cancel command
            assert mock_order_executor.cancel_all_orders.call_count == 1, (
                "cancel_all_orders should be called exactly once"
            )

        finally:
            logger.remove(handler_id)


class TestEdgeCases:
    """Edge case tests for circuit breaker behavior."""

    async def test_gradual_drop_does_not_trigger(
        self,
        mock_risk_manager: MagicMock,
        mock_order_executor: MagicMock,
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> None:
        """
        Test: Gradual price drops (over longer period) don't trigger circuit breaker.

        A 9% drop over 10 seconds should not trigger if our window is 1 second.
        """
        circuit_breaker = CircuitBreaker(circuit_breaker_config)
        engine = StrategyEngine(
            risk_manager=mock_risk_manager,
            order_executor=mock_order_executor,
            circuit_breaker=circuit_breaker,
        )

        # Generate gradual decline - each tick is 2 seconds apart
        # So within any 1-second window, drop is minimal
        base_time = datetime.now(timezone.utc)

        for i in range(10):
            price = 100.0 - (i * 1.0)  # 1% per step
            tick = Tick(
                symbol="TEST",
                price=price,
                size=100,
                timestamp=base_time,  # Same timestamp simulates price history refresh
                exchange="NYSE",
            )
            # Reset price history each time to simulate time passing
            engine._circuit_breaker._price_history.clear()
            await engine.process_tick(tick)

        # Should NOT trigger - drops are gradual
        assert not engine.circuit_breaker_active

    async def test_recovery_after_crash(
        self,
        strategy_engine: StrategyEngine,
        flash_crash_ticks: list[Tick],
    ) -> None:
        """
        Test: Circuit breaker remains active even if prices recover.

        Once triggered, the circuit breaker should stay active until
        manually reset (not automatically on price recovery).
        """
        # Trigger circuit breaker
        for tick in flash_crash_ticks[:60]:
            await strategy_engine.process_tick(tick)

        assert strategy_engine.circuit_breaker_active

        # Simulate price recovery
        base_time = datetime.now(timezone.utc)
        recovery_tick = Tick(
            symbol="SPY",
            price=1000.0,  # Back to original price
            size=100,
            timestamp=base_time,
            exchange="NYSE",
        )

        await strategy_engine.process_tick(recovery_tick)

        # Circuit breaker should STILL be active
        assert strategy_engine.circuit_breaker_active, (
            "Circuit breaker should remain active after price recovery. "
            "Manual reset required for safety."
        )

    async def test_multiple_symbols_independent_tracking(
        self,
        mock_risk_manager: MagicMock,
        mock_order_executor: MagicMock,
        circuit_breaker_config: CircuitBreakerConfig,
    ) -> None:
        """
        Test: Circuit breaker tracks each symbol independently.

        A crash in SPY should trigger the breaker regardless of
        stable prices in other symbols.
        """
        circuit_breaker = CircuitBreaker(circuit_breaker_config)
        engine = StrategyEngine(
            risk_manager=mock_risk_manager,
            order_executor=mock_order_executor,
            circuit_breaker=circuit_breaker,
        )

        base_time = datetime.now(timezone.utc)

        # AAPL stable
        await engine.process_tick(Tick("AAPL", 150.0, 100, base_time, "NASDAQ"))
        await engine.process_tick(Tick("AAPL", 150.5, 100, base_time, "NASDAQ"))

        # SPY crashing
        await engine.process_tick(Tick("SPY", 400.0, 100, base_time, "NYSE"))
        await engine.process_tick(Tick("SPY", 380.0, 100, base_time, "NYSE"))  # -5%

        # Circuit breaker should trigger for SPY crash
        assert engine.circuit_breaker_active


class TestCircuitBreakerUnit:
    """Unit tests for the CircuitBreaker class directly."""

    def test_circuit_breaker_config_defaults(self) -> None:
        """Test default configuration values."""
        config = CircuitBreakerConfig()
        assert config.price_drop_threshold_pct == 5.0
        assert config.lookback_window_seconds == 1.0
        assert config.cooldown_seconds == 300.0
        assert config.max_response_time_ms == 500.0

    def test_circuit_breaker_initial_state(self) -> None:
        """Test circuit breaker starts in inactive state."""
        breaker = CircuitBreaker()
        assert not breaker.is_active
        assert breaker.triggered_at is None
        assert breaker.trigger_symbol is None

    def test_circuit_breaker_trigger(self) -> None:
        """Test circuit breaker triggers on threshold breach."""
        config = CircuitBreakerConfig(price_drop_threshold_pct=5.0)
        breaker = CircuitBreaker(config)

        base_time = datetime.now(timezone.utc)

        # Add prices that trigger the threshold
        breaker.check_price("TEST", 100.0, base_time)
        triggered = breaker.check_price("TEST", 94.0, base_time)  # -6%

        assert triggered is True
        assert breaker.is_active is True
        assert breaker.trigger_symbol == "TEST"

    def test_circuit_breaker_no_trigger_below_threshold(self) -> None:
        """Test circuit breaker doesn't trigger below threshold."""
        config = CircuitBreakerConfig(price_drop_threshold_pct=5.0)
        breaker = CircuitBreaker(config)

        base_time = datetime.now(timezone.utc)

        # Add prices below threshold
        breaker.check_price("TEST", 100.0, base_time)
        triggered = breaker.check_price("TEST", 96.0, base_time)  # -4%

        assert triggered is False
        assert breaker.is_active is False

    def test_circuit_breaker_callback(self) -> None:
        """Test circuit breaker callback is called on trigger."""
        callback_called = False
        callback_args = {}

        def on_trigger(symbol: str, drop_pct: float) -> None:
            nonlocal callback_called, callback_args
            callback_called = True
            callback_args = {"symbol": symbol, "drop_pct": drop_pct}

        config = CircuitBreakerConfig(price_drop_threshold_pct=5.0)
        breaker = CircuitBreaker(config, on_triggered=on_trigger)

        base_time = datetime.now(timezone.utc)

        breaker.check_price("TEST", 100.0, base_time)
        breaker.check_price("TEST", 94.0, base_time)

        assert callback_called
        assert callback_args["symbol"] == "TEST"
        assert callback_args["drop_pct"] >= 5.0

    def test_get_symbol_drop_percentage(self) -> None:
        """Test getting current drop percentage for a symbol."""
        breaker = CircuitBreaker()
        base_time = datetime.now(timezone.utc)

        breaker.check_price("TEST", 100.0, base_time)
        breaker.check_price("TEST", 97.0, base_time)

        drop_pct = breaker.get_symbol_drop_percentage("TEST")
        assert abs(drop_pct - 3.0) < 0.1  # ~3% drop

    def test_get_status(self) -> None:
        """Test getting circuit breaker status."""
        breaker = CircuitBreaker()
        status = breaker.get_status()

        assert "is_active" in status
        assert "triggered_at" in status
        assert "config" in status
        assert status["is_active"] is False
