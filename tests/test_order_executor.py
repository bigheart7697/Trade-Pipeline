"""
Tests for the OrderExecutor module.

Tests reliable order submission, cancellation, state reconciliation,
lifecycle management, and IExecutionHandler interface implementation.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.execution.order_manager import (
    OrderExecutor,
    OrderState,
    OrderStatus,
    OrderTimeoutError,
)
from src.interfaces import (
    ExecutionResult,
    OrderAction,
    OrderEvent,
    OrderType,
)

if TYPE_CHECKING:
    pass


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_ib() -> MagicMock:
    """Create a mock IB instance."""
    ib = MagicMock()
    ib.orderStatusEvent = MagicMock()
    ib.orderStatusEvent.__iadd__ = MagicMock(return_value=ib.orderStatusEvent)
    ib.orderStatusEvent.__isub__ = MagicMock(return_value=ib.orderStatusEvent)
    return ib


@pytest.fixture
def mock_connection(mock_ib: MagicMock) -> MagicMock:
    """Create a mock IBKRConnection."""
    connection = MagicMock()
    connection.ib = mock_ib
    connection.is_connected = True
    connection.require_connection = MagicMock()
    return connection


@pytest.fixture
def order_executor(mock_connection: MagicMock) -> OrderExecutor:
    """Create an OrderExecutor with mock connection."""
    return OrderExecutor(
        connection=mock_connection,
        pending_submit_timeout=0.5,  # Short timeout for tests
        reconciliation_interval=0.5,  # Short interval for tests
    )


@pytest.fixture
def mock_trade() -> MagicMock:
    """Create a mock Trade object."""
    trade = MagicMock()
    trade.order = MagicMock()
    trade.order.orderId = 12345
    trade.order.action = "BUY"
    trade.order.totalQuantity = 100
    trade.order.orderType = "MKT"
    trade.contract = MagicMock()
    trade.contract.symbol = "AAPL"
    trade.orderStatus = MagicMock()
    trade.orderStatus.status = "Submitted"
    trade.orderStatus.filled = 0.0
    trade.orderStatus.remaining = 100.0
    trade.orderStatus.avgFillPrice = 0.0
    trade.orderStatus.permId = 99999
    return trade


@pytest.fixture
def mock_contract() -> MagicMock:
    """Create a mock Contract."""
    contract = MagicMock()
    contract.symbol = "AAPL"
    contract.exchange = "SMART"
    contract.currency = "USD"
    return contract


@pytest.fixture
def mock_order() -> MagicMock:
    """Create a mock Order."""
    order = MagicMock()
    order.orderId = 12345
    order.action = "BUY"
    order.totalQuantity = 100
    order.orderType = "MKT"
    return order


# =============================================================================
# TestOrderSubmission
# =============================================================================


class TestOrderSubmission:
    """Tests for order submission functionality."""

    @pytest.mark.asyncio
    async def test_submit_order_reliable_success(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
        mock_trade: MagicMock,
        mock_contract: MagicMock,
        mock_order: MagicMock,
    ) -> None:
        """Test successful order submission with acknowledgement within timeout."""
        # Setup: placeOrder returns the trade, status changes to Submitted
        mock_connection.ib.placeOrder.return_value = mock_trade

        # Track the callback added to orderStatusEvent
        status_callback = None

        def capture_callback(callback: MagicMock) -> MagicMock:
            nonlocal status_callback
            status_callback = callback
            return mock_connection.ib.orderStatusEvent

        mock_connection.ib.orderStatusEvent.__iadd__.side_effect = capture_callback

        async def simulate_acknowledgement() -> MagicMock:
            """Simulate IBKR acknowledging the order after a short delay."""
            await asyncio.sleep(0.1)
            if status_callback:
                # Change status to Submitted (not PendingSubmit)
                mock_trade.orderStatus.status = "Submitted"
                status_callback(mock_trade)
            return mock_trade

        # Start the acknowledgement simulation
        asyncio.create_task(simulate_acknowledgement())

        # Execute
        result = await order_executor.submit_order_reliable(mock_contract, mock_order)

        # Verify
        assert result == mock_trade
        mock_connection.require_connection.assert_called()
        mock_connection.ib.placeOrder.assert_called_once_with(mock_contract, mock_order)

    @pytest.mark.asyncio
    async def test_submit_order_timeout(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
        mock_trade: MagicMock,
        mock_contract: MagicMock,
        mock_order: MagicMock,
    ) -> None:
        """Test order timeout when stuck in PendingSubmit state."""
        # Setup: order stays in PendingSubmit
        mock_trade.orderStatus.status = "PendingSubmit"
        mock_connection.ib.placeOrder.return_value = mock_trade

        # Execute and verify
        with pytest.raises(OrderTimeoutError) as exc_info:
            await order_executor.submit_order_reliable(mock_contract, mock_order)

        assert exc_info.value.order_id == 12345
        assert exc_info.value.timeout_seconds == 0.5

        # Verify cancel was called
        mock_connection.ib.cancelOrder.assert_called_once_with(mock_order)

        # Verify order removed from tracking
        assert 12345 not in order_executor._active_orders

    @pytest.mark.asyncio
    async def test_order_added_to_tracking(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
        mock_trade: MagicMock,
        mock_contract: MagicMock,
        mock_order: MagicMock,
    ) -> None:
        """Test that submitted order is added to _active_orders tracking."""
        # Setup: immediate acknowledgement
        mock_trade.orderStatus.status = "Submitted"
        mock_connection.ib.placeOrder.return_value = mock_trade

        # Track callback
        status_callback = None

        def capture_callback(callback: MagicMock) -> MagicMock:
            nonlocal status_callback
            status_callback = callback
            return mock_connection.ib.orderStatusEvent

        mock_connection.ib.orderStatusEvent.__iadd__.side_effect = capture_callback

        async def simulate_acknowledgement() -> None:
            await asyncio.sleep(0.05)
            if status_callback:
                status_callback(mock_trade)

        asyncio.create_task(simulate_acknowledgement())

        # Execute
        await order_executor.submit_order_reliable(mock_contract, mock_order)

        # Verify order is tracked
        assert 12345 in order_executor._active_orders
        order_state = order_executor._active_orders[12345]
        assert order_state.symbol == "AAPL"
        assert order_state.action == "BUY"
        assert order_state.quantity == 100

    @pytest.mark.asyncio
    async def test_order_status_event_updates_state(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
        mock_trade: MagicMock,
    ) -> None:
        """Test that orderStatusEvent callback properly updates order state."""
        # Manually add an order to tracking
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.SUBMITTED,
        )
        order_executor._active_orders[12345] = order_state

        # Simulate partial fill
        mock_trade.orderStatus.status = "Submitted"
        mock_trade.orderStatus.filled = 50.0
        mock_trade.orderStatus.avgFillPrice = 150.50
        mock_trade.orderStatus.permId = 99999

        # Call the event handler directly
        order_executor._on_order_status(mock_trade)

        # Verify state updated
        updated_state = order_executor._active_orders[12345]
        assert updated_state.filled_quantity == 50.0
        assert updated_state.avg_fill_price == 150.50
        assert updated_state.perm_id == 99999

    @pytest.mark.asyncio
    async def test_order_status_event_removes_terminal_orders(
        self,
        order_executor: OrderExecutor,
        mock_trade: MagicMock,
    ) -> None:
        """Test that terminal status removes order from tracking."""
        # Manually add an order to tracking
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.SUBMITTED,
        )
        order_executor._active_orders[12345] = order_state

        # Simulate filled order
        mock_trade.orderStatus.status = "Filled"
        mock_trade.orderStatus.filled = 100.0
        mock_trade.orderStatus.avgFillPrice = 150.50
        mock_trade.orderStatus.permId = 99999

        # Call the event handler
        order_executor._on_order_status(mock_trade)

        # Verify order removed from tracking
        assert 12345 not in order_executor._active_orders


# =============================================================================
# TestOrderCancellation
# =============================================================================


class TestOrderCancellation:
    """Tests for order cancellation functionality."""

    @pytest.mark.asyncio
    async def test_cancel_order_success(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test successful cancellation of a tracked order."""
        # Setup: add order to tracking
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.SUBMITTED,
        )
        order_executor._active_orders[12345] = order_state

        # Mock openTrades to return the trade
        mock_trade = MagicMock()
        mock_trade.order.orderId = 12345
        mock_connection.ib.openTrades.return_value = [mock_trade]

        # Execute
        result = await order_executor.cancel_order(12345)

        # Verify
        assert result is True
        mock_connection.ib.cancelOrder.assert_called_once_with(mock_trade.order)

    @pytest.mark.asyncio
    async def test_cancel_order_not_found(
        self,
        order_executor: OrderExecutor,
    ) -> None:
        """Test cancel returns False for unknown order."""
        # Execute - order not in tracking
        result = await order_executor.cancel_order(99999)

        # Verify
        assert result is False

    @pytest.mark.asyncio
    async def test_cancel_order_already_terminal(
        self,
        order_executor: OrderExecutor,
    ) -> None:
        """Test cancel returns False for orders already in terminal state."""
        # Setup: add filled order to tracking
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.FILLED,
        )
        order_executor._active_orders[12345] = order_state

        # Execute
        result = await order_executor.cancel_order(12345)

        # Verify
        assert result is False

    @pytest.mark.asyncio
    async def test_cancel_order_cancelled_status(
        self,
        order_executor: OrderExecutor,
    ) -> None:
        """Test cancel returns False for already cancelled orders."""
        # Setup: add cancelled order to tracking
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.CANCELLED,
        )
        order_executor._active_orders[12345] = order_state

        # Execute
        result = await order_executor.cancel_order(12345)

        # Verify
        assert result is False

    @pytest.mark.asyncio
    async def test_cancel_all_orders(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test cancelling multiple orders."""
        # Setup: add multiple orders to tracking
        for order_id in [100, 101, 102]:
            order_state = OrderState(
                order_id=order_id,
                symbol="AAPL",
                action="BUY",
                quantity=100,
                status=OrderStatus.SUBMITTED,
            )
            order_executor._active_orders[order_id] = order_state

        # Mock openTrades to return all orders
        mock_trades = []
        for order_id in [100, 101, 102]:
            trade = MagicMock()
            trade.order.orderId = order_id
            mock_trades.append(trade)
        mock_connection.ib.openTrades.return_value = mock_trades

        # Execute
        cancelled_count = await order_executor.cancel_all_orders()

        # Verify
        assert cancelled_count == 3
        assert mock_connection.ib.cancelOrder.call_count == 3


# =============================================================================
# TestStateReconciliation
# =============================================================================


class TestStateReconciliation:
    """Tests for state reconciliation functionality."""

    @pytest.mark.asyncio
    async def test_reconcile_no_drift(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test reconciliation when local state matches IBKR."""
        # Setup: local order
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.SUBMITTED,
            filled_quantity=0.0,
        )
        order_executor._active_orders[12345] = order_state

        # Mock IBKR state - matches local
        mock_trade = MagicMock()
        mock_trade.order.orderId = 12345
        mock_trade.orderStatus.status = "Submitted"
        mock_trade.orderStatus.filled = 0.0
        mock_trade.orderStatus.avgFillPrice = 0.0
        mock_trade.orderStatus.permId = 99999
        mock_connection.ib.openTrades.return_value = [mock_trade]

        # Execute
        await order_executor.reconcile_state()

        # Verify - order still tracked with same status
        assert 12345 in order_executor._active_orders
        assert order_executor._active_orders[12345].status == OrderStatus.SUBMITTED

    @pytest.mark.asyncio
    async def test_reconcile_missing_from_ibkr(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test reconciliation removes order missing from IBKR."""
        # Setup: local order that IBKR doesn't have
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.SUBMITTED,
        )
        order_executor._active_orders[12345] = order_state

        # Mock IBKR - no open trades
        mock_connection.ib.openTrades.return_value = []

        # Execute
        await order_executor.reconcile_state()

        # Verify - order removed from tracking
        assert 12345 not in order_executor._active_orders

    @pytest.mark.asyncio
    async def test_reconcile_status_mismatch(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test reconciliation updates local status to match IBKR."""
        # Setup: local order with different status
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.PENDING_SUBMIT,
            filled_quantity=0.0,
        )
        order_executor._active_orders[12345] = order_state

        # Mock IBKR - order is Submitted
        mock_trade = MagicMock()
        mock_trade.order.orderId = 12345
        mock_trade.orderStatus.status = "Submitted"
        mock_trade.orderStatus.filled = 0.0
        mock_trade.orderStatus.avgFillPrice = 0.0
        mock_trade.orderStatus.permId = 99999
        mock_connection.ib.openTrades.return_value = [mock_trade]

        # Execute
        await order_executor.reconcile_state()

        # Verify - local status updated
        assert 12345 in order_executor._active_orders
        assert order_executor._active_orders[12345].status == OrderStatus.SUBMITTED

    @pytest.mark.asyncio
    async def test_reconcile_fill_quantity_mismatch(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test reconciliation updates local fill quantity to match IBKR."""
        # Setup: local order with different fill quantity
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.SUBMITTED,
            filled_quantity=0.0,
            avg_fill_price=0.0,
        )
        order_executor._active_orders[12345] = order_state

        # Mock IBKR - partial fill
        mock_trade = MagicMock()
        mock_trade.order.orderId = 12345
        mock_trade.orderStatus.status = "Submitted"
        mock_trade.orderStatus.filled = 50.0
        mock_trade.orderStatus.avgFillPrice = 150.50
        mock_trade.orderStatus.permId = 99999
        mock_connection.ib.openTrades.return_value = [mock_trade]

        # Execute
        await order_executor.reconcile_state()

        # Verify - local fill quantity updated
        assert order_executor._active_orders[12345].filled_quantity == 50.0
        assert order_executor._active_orders[12345].avg_fill_price == 150.50

    @pytest.mark.asyncio
    async def test_reconciliation_loop_runs(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test that background reconciliation task executes periodically."""
        mock_connection.ib.openTrades.return_value = []

        # Start the executor
        await order_executor.start()

        try:
            # Wait for a couple reconciliation cycles
            await asyncio.sleep(1.2)

            # Verify reqOpenOrders was called multiple times
            # (at least twice in 1.2 seconds with 0.5s interval)
            assert mock_connection.ib.reqOpenOrders.call_count >= 2
        finally:
            await order_executor.stop()

    @pytest.mark.asyncio
    async def test_reconcile_terminal_status_removes_order(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test reconciliation removes order when IBKR shows terminal status."""
        # Setup: local order with active status
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.SUBMITTED,
        )
        order_executor._active_orders[12345] = order_state

        # Mock IBKR - order is now Filled (terminal)
        mock_trade = MagicMock()
        mock_trade.order.orderId = 12345
        mock_trade.orderStatus.status = "Filled"
        mock_trade.orderStatus.filled = 100.0
        mock_trade.orderStatus.avgFillPrice = 150.50
        mock_trade.orderStatus.permId = 99999
        mock_connection.ib.openTrades.return_value = [mock_trade]

        # Execute
        await order_executor.reconcile_state()

        # Verify - order removed from tracking after terminal status
        assert 12345 not in order_executor._active_orders


# =============================================================================
# TestLifecycle
# =============================================================================


class TestLifecycle:
    """Tests for lifecycle management."""

    @pytest.mark.asyncio
    async def test_start_registers_handlers(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test that start() registers event handlers."""
        mock_connection.ib.openTrades.return_value = []

        await order_executor.start()

        try:
            # Verify event handler was registered
            mock_connection.ib.orderStatusEvent.__iadd__.assert_called_once()
            assert order_executor._handlers_registered is True
            assert order_executor.is_running is True
        finally:
            await order_executor.stop()

    @pytest.mark.asyncio
    async def test_stop_unregisters_handlers(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test that stop() unregisters event handlers."""
        mock_connection.ib.openTrades.return_value = []

        await order_executor.start()
        await order_executor.stop()

        # Verify event handler was unregistered
        mock_connection.ib.orderStatusEvent.__isub__.assert_called_once()
        assert order_executor._handlers_registered is False
        assert order_executor.is_running is False

    @pytest.mark.asyncio
    async def test_context_manager(
        self,
        mock_connection: MagicMock,
    ) -> None:
        """Test async context manager (async with) usage."""
        mock_connection.ib.openTrades.return_value = []

        executor = OrderExecutor(
            connection=mock_connection,
            pending_submit_timeout=0.5,
            reconciliation_interval=0.5,
        )

        async with executor as ctx_executor:
            assert ctx_executor is executor
            assert ctx_executor.is_running is True
            mock_connection.ib.orderStatusEvent.__iadd__.assert_called_once()

        # After exiting context
        assert executor.is_running is False
        mock_connection.ib.orderStatusEvent.__isub__.assert_called_once()

    @pytest.mark.asyncio
    async def test_start_already_running(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test that calling start() when already running is safe."""
        mock_connection.ib.openTrades.return_value = []

        await order_executor.start()
        try:
            # Second start should be no-op
            await order_executor.start()
            assert order_executor.is_running is True
        finally:
            await order_executor.stop()

    @pytest.mark.asyncio
    async def test_stop_when_not_running(
        self,
        order_executor: OrderExecutor,
    ) -> None:
        """Test that calling stop() when not running is safe."""
        # Should not raise
        await order_executor.stop()
        assert order_executor.is_running is False

    @pytest.mark.asyncio
    async def test_reconciliation_task_stopped(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test that reconciliation task is properly stopped."""
        mock_connection.ib.openTrades.return_value = []

        await order_executor.start()
        assert order_executor._reconciliation_task is not None
        task = order_executor._reconciliation_task

        await order_executor.stop()

        # Task should be cancelled/done
        assert task.done() or task.cancelled()
        assert order_executor._reconciliation_task is None


# =============================================================================
# TestIExecutionHandler
# =============================================================================


class TestIExecutionHandler:
    """Tests for IExecutionHandler interface implementation."""

    @pytest.mark.asyncio
    async def test_execute_order_market(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test market order execution through execute_order interface."""
        # Setup mock trade response
        mock_trade = MagicMock()
        mock_trade.order.orderId = 12345
        mock_trade.orderStatus.status = "Submitted"
        mock_trade.orderStatus.filled = 0.0
        mock_trade.orderStatus.avgFillPrice = 0.0
        mock_trade.orderStatus.permId = 99999
        mock_trade.orderStatus.remaining = 100.0
        mock_trade.contract = MagicMock()
        mock_trade.contract.symbol = "AAPL"
        mock_trade.order.action = "BUY"
        mock_trade.order.totalQuantity = 100

        mock_connection.ib.placeOrder.return_value = mock_trade

        # Capture callback for acknowledgement
        status_callback = None

        def capture_callback(callback: MagicMock) -> MagicMock:
            nonlocal status_callback
            status_callback = callback
            return mock_connection.ib.orderStatusEvent

        mock_connection.ib.orderStatusEvent.__iadd__.side_effect = capture_callback

        async def simulate_acknowledgement() -> None:
            await asyncio.sleep(0.05)
            if status_callback:
                status_callback(mock_trade)

        asyncio.create_task(simulate_acknowledgement())

        # Create order event
        order_event = OrderEvent(
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            order_type=OrderType.MARKET,
            timestamp=datetime.now(timezone.utc),
        )

        # Execute
        with patch("src.execution.order_manager.Stock") as mock_stock, \
             patch("src.execution.order_manager.MarketOrder") as mock_market_order:
            mock_stock.return_value = MagicMock()
            mock_market_order.return_value = MagicMock()

            result = await order_executor.execute_order(order_event)

        # Verify
        assert result.success is True
        assert result.order_id == 12345
        assert result.symbol == "AAPL"
        assert result.action == OrderAction.BUY
        assert result.quantity == 100

    @pytest.mark.asyncio
    async def test_execute_order_limit(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test limit order execution with price."""
        # Setup mock trade response
        mock_trade = MagicMock()
        mock_trade.order.orderId = 12346
        mock_trade.orderStatus.status = "Submitted"
        mock_trade.orderStatus.filled = 0.0
        mock_trade.orderStatus.avgFillPrice = 0.0
        mock_trade.orderStatus.permId = 99998
        mock_trade.orderStatus.remaining = 50.0
        mock_trade.contract = MagicMock()
        mock_trade.contract.symbol = "MSFT"
        mock_trade.order.action = "SELL"
        mock_trade.order.totalQuantity = 50

        mock_connection.ib.placeOrder.return_value = mock_trade

        # Capture callback
        status_callback = None

        def capture_callback(callback: MagicMock) -> MagicMock:
            nonlocal status_callback
            status_callback = callback
            return mock_connection.ib.orderStatusEvent

        mock_connection.ib.orderStatusEvent.__iadd__.side_effect = capture_callback

        async def simulate_acknowledgement() -> None:
            await asyncio.sleep(0.05)
            if status_callback:
                status_callback(mock_trade)

        asyncio.create_task(simulate_acknowledgement())

        # Create limit order event
        order_event = OrderEvent(
            symbol="MSFT",
            action=OrderAction.SELL,
            quantity=50,
            order_type=OrderType.LIMIT,
            limit_price=400.50,
            timestamp=datetime.now(timezone.utc),
        )

        # Execute
        with patch("src.execution.order_manager.Stock") as mock_stock, \
             patch("src.execution.order_manager.LimitOrder") as mock_limit_order:
            mock_stock.return_value = MagicMock()
            mock_limit_order.return_value = MagicMock()

            result = await order_executor.execute_order(order_event)

        # Verify
        assert result.success is True
        assert result.order_id == 12346
        assert result.symbol == "MSFT"
        assert result.action == OrderAction.SELL
        mock_limit_order.assert_called_once_with("SELL", 50, 400.50)

    @pytest.mark.asyncio
    async def test_execute_order_missing_limit_price(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test limit order without limit price returns error result."""
        # Create limit order event without limit_price
        # Note: OrderEvent validates this, so we need to bypass validation
        order_event = MagicMock(spec=OrderEvent)
        order_event.symbol = "AAPL"
        order_event.action = OrderAction.BUY
        order_event.quantity = 100
        order_event.order_type = OrderType.LIMIT
        order_event.limit_price = None
        order_event.stop_price = None

        # Execute
        with patch("src.execution.order_manager.Stock") as mock_stock:
            mock_stock.return_value = MagicMock()
            result = await order_executor.execute_order(order_event)

        # Verify error result
        assert result.success is False
        assert result.symbol == "AAPL"
        assert result.action == OrderAction.BUY
        assert "Limit price required" in str(result.error_message)

    @pytest.mark.asyncio
    async def test_execute_order_missing_stop_price(
        self,
        order_executor: OrderExecutor,
        mock_connection: MagicMock,
    ) -> None:
        """Test stop order without stop price returns error result."""
        # Create stop order event without stop_price
        order_event = MagicMock(spec=OrderEvent)
        order_event.symbol = "AAPL"
        order_event.action = OrderAction.BUY
        order_event.quantity = 100
        order_event.order_type = OrderType.STOP
        order_event.limit_price = None
        order_event.stop_price = None

        # Execute
        with patch("src.execution.order_manager.Stock") as mock_stock:
            mock_stock.return_value = MagicMock()
            result = await order_executor.execute_order(order_event)

        # Verify error result
        assert result.success is False
        assert "Stop price required" in str(result.error_message)

    def test_get_order_status(
        self,
        order_executor: OrderExecutor,
    ) -> None:
        """Test get_order_status returns ExecutionResult for tracked order."""
        # Setup: add order to tracking
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
            status=OrderStatus.SUBMITTED,
            filled_quantity=50.0,
            avg_fill_price=150.50,
        )
        order_executor._active_orders[12345] = order_state

        # Execute
        result = order_executor.get_order_status(12345)

        # Verify
        assert result is not None
        assert result.success is False  # Not filled yet
        assert result.order_id == 12345
        assert result.symbol == "AAPL"
        assert result.action == OrderAction.BUY
        assert result.quantity == 100
        assert result.filled_quantity == 50.0
        assert result.avg_fill_price == 150.50

    def test_get_order_status_not_found(
        self,
        order_executor: OrderExecutor,
    ) -> None:
        """Test get_order_status returns None for unknown order."""
        result = order_executor.get_order_status(99999)
        assert result is None

    def test_get_order_status_filled(
        self,
        order_executor: OrderExecutor,
    ) -> None:
        """Test get_order_status shows success=True for filled orders."""
        # Setup: add filled order to tracking
        order_state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="SELL",
            quantity=100,
            status=OrderStatus.FILLED,
            filled_quantity=100.0,
            avg_fill_price=155.00,
        )
        order_executor._active_orders[12345] = order_state

        # Execute
        result = order_executor.get_order_status(12345)

        # Verify
        assert result is not None
        assert result.success is True  # Filled
        assert result.action == OrderAction.SELL
        assert result.filled_quantity == 100.0

    def test_active_order_count(
        self,
        order_executor: OrderExecutor,
    ) -> None:
        """Test active_order_count property."""
        assert order_executor.active_order_count == 0

        # Add some orders
        for order_id in [100, 101, 102]:
            order_state = OrderState(
                order_id=order_id,
                symbol="AAPL",
                action="BUY",
                quantity=100,
                status=OrderStatus.SUBMITTED,
            )
            order_executor._active_orders[order_id] = order_state

        assert order_executor.active_order_count == 3


# =============================================================================
# TestOrderStatusEnum
# =============================================================================


class TestOrderStatusEnum:
    """Tests for OrderStatus enum."""

    def test_from_ibkr_status_mapping(self) -> None:
        """Test IBKR status string to enum conversion."""
        assert OrderStatus.from_ibkr_status("PendingSubmit") == OrderStatus.PENDING_SUBMIT
        assert OrderStatus.from_ibkr_status("PendingCancel") == OrderStatus.PENDING_CANCEL
        assert OrderStatus.from_ibkr_status("PreSubmitted") == OrderStatus.PRE_SUBMITTED
        assert OrderStatus.from_ibkr_status("Submitted") == OrderStatus.SUBMITTED
        assert OrderStatus.from_ibkr_status("ApiPending") == OrderStatus.API_PENDING
        assert OrderStatus.from_ibkr_status("ApiCancelled") == OrderStatus.API_CANCELLED
        assert OrderStatus.from_ibkr_status("Cancelled") == OrderStatus.CANCELLED
        assert OrderStatus.from_ibkr_status("Filled") == OrderStatus.FILLED
        assert OrderStatus.from_ibkr_status("Inactive") == OrderStatus.INACTIVE

    def test_from_ibkr_status_unknown(self) -> None:
        """Test unknown status defaults to INACTIVE."""
        assert OrderStatus.from_ibkr_status("Unknown") == OrderStatus.INACTIVE
        assert OrderStatus.from_ibkr_status("") == OrderStatus.INACTIVE

    def test_is_terminal(self) -> None:
        """Test terminal status detection."""
        assert OrderStatus.CANCELLED.is_terminal() is True
        assert OrderStatus.FILLED.is_terminal() is True
        assert OrderStatus.INACTIVE.is_terminal() is True
        assert OrderStatus.API_CANCELLED.is_terminal() is True

        assert OrderStatus.PENDING_SUBMIT.is_terminal() is False
        assert OrderStatus.SUBMITTED.is_terminal() is False
        assert OrderStatus.PRE_SUBMITTED.is_terminal() is False

    def test_is_active(self) -> None:
        """Test active status detection."""
        assert OrderStatus.PENDING_SUBMIT.is_active() is True
        assert OrderStatus.SUBMITTED.is_active() is True
        assert OrderStatus.PRE_SUBMITTED.is_active() is True

        assert OrderStatus.CANCELLED.is_active() is False
        assert OrderStatus.FILLED.is_active() is False


# =============================================================================
# TestOrderState
# =============================================================================


class TestOrderState:
    """Tests for OrderState model."""

    def test_order_state_creation(self) -> None:
        """Test creating an OrderState."""
        state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
        )

        assert state.order_id == 12345
        assert state.symbol == "AAPL"
        assert state.action == "BUY"
        assert state.quantity == 100
        assert state.filled_quantity == 0.0
        assert state.avg_fill_price == 0.0
        assert state.status == OrderStatus.PENDING_SUBMIT
        assert state.perm_id == 0

    def test_order_state_update_from_trade(self) -> None:
        """Test updating OrderState from Trade object."""
        state = OrderState(
            order_id=12345,
            symbol="AAPL",
            action="BUY",
            quantity=100,
        )

        # Create mock trade
        mock_trade = MagicMock()
        mock_trade.orderStatus.status = "Submitted"
        mock_trade.orderStatus.filled = 50.0
        mock_trade.orderStatus.avgFillPrice = 150.50
        mock_trade.orderStatus.permId = 99999

        # Update from trade
        state.update_from_trade(mock_trade)

        assert state.status == OrderStatus.SUBMITTED
        assert state.filled_quantity == 50.0
        assert state.avg_fill_price == 150.50
        assert state.perm_id == 99999


# =============================================================================
# TestOrderTimeoutError
# =============================================================================


class TestOrderTimeoutError:
    """Tests for OrderTimeoutError exception."""

    def test_exception_attributes(self) -> None:
        """Test exception has correct attributes."""
        error = OrderTimeoutError(order_id=12345, timeout_seconds=5.0)

        assert error.order_id == 12345
        assert error.timeout_seconds == 5.0
        assert "12345" in str(error)
        assert "5.0" in str(error)

    def test_exception_message(self) -> None:
        """Test exception message format."""
        error = OrderTimeoutError(order_id=12345, timeout_seconds=5.0)
        assert str(error) == "Order 12345 timed out after 5.0s in PendingSubmit state"

