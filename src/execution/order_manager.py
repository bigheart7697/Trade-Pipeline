"""
Order execution and management module with reliable submission and state reconciliation.

Provides:
- Reliable order submission with timeout handling
- Active order tracking with state management
- Background reconciliation with IBKR source of truth
- Automatic detection and logging of state drift

Implements the IExecutionHandler interface from src.interfaces.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from enum import Enum, auto
from typing import TYPE_CHECKING, Any

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from src.interfaces import (
    ExecutionResult,
    IExecutionHandler,
    OrderAction,
    OrderEvent,
    OrderType,
)
from src.metrics import get_metrics

if TYPE_CHECKING:
    from ib_insync import Contract, IB, Order, Trade

    from src.brokers import IBKRConnection


class OrderTimeoutError(Exception):
    """
    Raised when an order stays in PendingSubmit state for too long.

    This indicates IBKR has not acknowledged the order within the timeout period.
    The order is automatically cancelled when this error is raised.

    Attributes:
        order_id: The ID of the timed out order.
        timeout_seconds: The configured timeout duration.
    """

    def __init__(self, order_id: int, timeout_seconds: float) -> None:
        self.order_id = order_id
        self.timeout_seconds = timeout_seconds
        super().__init__(
            f"Order {order_id} timed out after {timeout_seconds}s in PendingSubmit state"
        )


class OrderStatus(Enum):
    """Order status enumeration matching IBKR order states."""

    PENDING_SUBMIT = auto()  # Order created, not yet sent to IBKR
    PENDING_CANCEL = auto()  # Cancel request sent, awaiting confirmation
    PRE_SUBMITTED = auto()  # Order sent, awaiting IBKR acknowledgement
    SUBMITTED = auto()  # Order acknowledged by IBKR
    API_PENDING = auto()  # Order pending API submission
    API_CANCELLED = auto()  # Order cancelled via API
    CANCELLED = auto()  # Order cancelled
    FILLED = auto()  # Order fully filled
    INACTIVE = auto()  # Order inactive (rejected, expired, etc.)

    @classmethod
    def from_ibkr_status(cls, status: str) -> "OrderStatus":
        """
        Convert IBKR status string to OrderStatus enum.

        Args:
            status: IBKR order status string.

        Returns:
            Corresponding OrderStatus enum value.
        """
        status_map = {
            "PendingSubmit": cls.PENDING_SUBMIT,
            "PendingCancel": cls.PENDING_CANCEL,
            "PreSubmitted": cls.PRE_SUBMITTED,
            "Submitted": cls.SUBMITTED,
            "ApiPending": cls.API_PENDING,
            "ApiCancelled": cls.API_CANCELLED,
            "Cancelled": cls.CANCELLED,
            "Filled": cls.FILLED,
            "Inactive": cls.INACTIVE,
        }
        return status_map.get(status, cls.INACTIVE)

    def is_terminal(self) -> bool:
        """Check if this status is a terminal state (order complete)."""
        return self in (
            OrderStatus.CANCELLED,
            OrderStatus.FILLED,
            OrderStatus.INACTIVE,
            OrderStatus.API_CANCELLED,
        )

    def is_active(self) -> bool:
        """Check if this status represents an active order."""
        return not self.is_terminal()


class OrderState(BaseModel):
    """
    Tracks the state of an order throughout its lifecycle.

    Attributes:
        order_id: Unique order identifier from IBKR.
        perm_id: Permanent order ID from IBKR (survives reconnections).
        symbol: Trading symbol.
        action: BUY or SELL.
        quantity: Total quantity ordered.
        filled_quantity: Quantity filled so far.
        avg_fill_price: Average fill price.
        status: Current order status.
        submitted_at: Timestamp when order was submitted.
        last_updated: Timestamp of last status update.
    """

    model_config = ConfigDict(extra="forbid")

    order_id: int = Field(..., description="IBKR order ID")
    perm_id: int = Field(default=0, description="Permanent order ID")
    symbol: str = Field(..., description="Trading symbol")
    action: str = Field(..., description="BUY or SELL")
    quantity: float = Field(..., ge=0, description="Total quantity")
    filled_quantity: float = Field(default=0.0, ge=0, description="Filled quantity")
    avg_fill_price: float = Field(default=0.0, ge=0, description="Average fill price")
    status: OrderStatus = Field(
        default=OrderStatus.PENDING_SUBMIT,
        description="Current order status",
    )
    submitted_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Submission timestamp",
    )
    last_updated: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Last update timestamp",
    )

    def update_from_trade(self, trade: "Trade") -> None:
        """
        Update state from an ib_insync Trade object.

        Args:
            trade: The Trade object with updated status.
        """
        order_status = trade.orderStatus
        self.status = OrderStatus.from_ibkr_status(order_status.status)
        self.filled_quantity = order_status.filled
        self.avg_fill_price = order_status.avgFillPrice
        self.perm_id = order_status.permId
        self.last_updated = datetime.now(timezone.utc)


class OrderExecutor(IExecutionHandler):
    """
    Reliable order execution manager with state tracking and reconciliation.

    Implements the IExecutionHandler interface for order execution.

    Manages the complete lifecycle of orders including:
    - Reliable submission with acknowledgement timeout
    - Real-time status tracking via orderStatus events
    - Background state reconciliation with IBKR
    - Automatic state drift detection and correction

    Example:
        >>> executor = OrderExecutor(connection=ibkr_conn)
        >>> await executor.start()
        >>> 
        >>> try:
        ...     trade = await executor.submit_order_reliable(contract, order)
        ...     print(f"Order submitted: {trade.order.orderId}")
        ... except OrderTimeoutError as e:
        ...     print(f"Order timed out: {e}")
        ... 
        >>> await executor.stop()

    Attributes:
        connection: IBKR connection wrapper.
        pending_submit_timeout: Timeout for PendingSubmit state (default: 5.0s).
        reconciliation_interval: Interval for state reconciliation (default: 30.0s).
    """

    # Configuration constants
    DEFAULT_PENDING_SUBMIT_TIMEOUT: float = 5.0
    DEFAULT_RECONCILIATION_INTERVAL: float = 30.0

    def __init__(
        self,
        connection: "IBKRConnection",
        *,
        pending_submit_timeout: float = DEFAULT_PENDING_SUBMIT_TIMEOUT,
        reconciliation_interval: float = DEFAULT_RECONCILIATION_INTERVAL,
    ) -> None:
        """
        Initialize the OrderExecutor.

        Args:
            connection: IBKR connection wrapper.
            pending_submit_timeout: Timeout for PendingSubmit state in seconds.
            reconciliation_interval: Interval for reconciliation task in seconds.
        """
        self._connection = connection
        self._pending_submit_timeout = pending_submit_timeout
        self._reconciliation_interval = reconciliation_interval

        # Active order tracking
        self._active_orders: dict[int, OrderState] = {}

        # Background task handles
        self._reconciliation_task: asyncio.Task[None] | None = None
        self._running = False

        # Event handlers tracking
        self._handlers_registered = False

        logger.info(
            "OrderExecutor initialized",
            pending_submit_timeout=pending_submit_timeout,
            reconciliation_interval=reconciliation_interval,
        )

    @property
    def active_orders(self) -> dict[int, OrderState]:
        """Get a copy of active orders dictionary."""
        return self._active_orders.copy()

    @property
    def active_order_count(self) -> int:
        """Get count of active orders."""
        return len(self._active_orders)

    @property
    def is_running(self) -> bool:
        """Check if the executor is running."""
        return self._running

    def _get_ib(self) -> "IB":
        """Get the underlying IB instance."""
        self._connection.require_connection()
        return self._connection.ib

    # =========================================================================
    # Event Handlers
    # =========================================================================

    def _on_order_status(
        self,
        trade: "Trade",
    ) -> None:
        """
        Handle orderStatus events from IBKR.

        Updates local state when order status changes.

        Args:
            trade: The Trade object with updated status.
        """
        order_id = trade.order.orderId
        status_str = trade.orderStatus.status
        metrics = get_metrics()

        logger.debug(
            "Order status update received",
            order_id=order_id,
            status=status_str,
            filled=trade.orderStatus.filled,
            remaining=trade.orderStatus.remaining,
        )

        # Update or create order state
        if order_id in self._active_orders:
            order_state = self._active_orders[order_id]
            old_status = order_state.status
            order_state.update_from_trade(trade)

            logger.info(
                "Order status changed",
                order_id=order_id,
                symbol=order_state.symbol,
                old_status=old_status.name,
                new_status=order_state.status.name,
                filled=order_state.filled_quantity,
                avg_price=order_state.avg_fill_price,
            )

            # Track fill metrics
            if order_state.status == OrderStatus.FILLED:
                metrics.inc_orders_filled(order_state.symbol, order_state.action)
                # Calculate fill latency
                fill_latency = (
                    datetime.now(timezone.utc) - order_state.submitted_at
                ).total_seconds()
                metrics.observe_order_fill_latency(fill_latency)

            # Remove from tracking if terminal state
            if order_state.status.is_terminal():
                self._remove_order(order_id, reason="terminal_state")
                metrics.set_active_orders(len(self._active_orders))
        else:
            # Order not in our tracking - could be from another client or TWS
            logger.debug(
                "Received status for untracked order",
                order_id=order_id,
                status=status_str,
            )

    def _register_event_handlers(self) -> None:
        """Register callbacks for ib_insync order events."""
        if self._handlers_registered:
            return

        ib = self._get_ib()
        ib.orderStatusEvent += self._on_order_status
        self._handlers_registered = True
        logger.debug("Order event handlers registered")

    def _unregister_event_handlers(self) -> None:
        """Unregister callbacks for ib_insync order events."""
        if not self._handlers_registered:
            return

        try:
            ib = self._connection.ib
            ib.orderStatusEvent -= self._on_order_status
        except Exception as e:
            logger.warning(f"Error unregistering event handlers: {e}")

        self._handlers_registered = False
        logger.debug("Order event handlers unregistered")

    # =========================================================================
    # Order Tracking
    # =========================================================================

    def _add_order(self, trade: "Trade") -> OrderState:
        """
        Add a new order to tracking.

        Args:
            trade: The Trade object from order submission.

        Returns:
            The created OrderState.
        """
        order = trade.order
        contract = trade.contract
        order_status = trade.orderStatus

        state = OrderState(
            order_id=order.orderId,
            perm_id=order_status.permId,
            symbol=contract.symbol,
            action=order.action,
            quantity=order.totalQuantity,
            filled_quantity=order_status.filled,
            avg_fill_price=order_status.avgFillPrice,
            status=OrderStatus.from_ibkr_status(order_status.status),
        )

        self._active_orders[order.orderId] = state

        logger.info(
            "Order added to tracking",
            order_id=order.orderId,
            symbol=state.symbol,
            action=state.action,
            quantity=state.quantity,
            status=state.status.name,
        )

        return state

    def _remove_order(self, order_id: int, *, reason: str = "unknown") -> None:
        """
        Remove an order from tracking.

        Args:
            order_id: The order ID to remove.
            reason: Reason for removal (for logging).
        """
        if order_id in self._active_orders:
            state = self._active_orders.pop(order_id)
            logger.info(
                "Order removed from tracking",
                order_id=order_id,
                symbol=state.symbol,
                final_status=state.status.name,
                reason=reason,
            )

    # =========================================================================
    # Order Submission
    # =========================================================================

    async def submit_order_reliable(
        self,
        contract: "Contract",
        order: "Order",
    ) -> "Trade":
        """
        Submit an order with reliable acknowledgement handling.

        Submits the order and waits for IBKR acknowledgement. If the order
        stays in PendingSubmit state for longer than the timeout, it is
        automatically cancelled and an OrderTimeoutError is raised.

        Args:
            contract: The contract to trade.
            order: The order specification.

        Returns:
            The Trade object for the submitted order.

        Raises:
            OrderTimeoutError: If order stays in PendingSubmit too long.
            ConnectionError: If not connected to IBKR.

        Example:
            >>> contract = Stock("AAPL", "SMART", "USD")
            >>> order = MarketOrder("BUY", 100)
            >>> trade = await executor.submit_order_reliable(contract, order)
        """
        self._connection.require_connection()
        ib = self._get_ib()

        # Submit the order
        trade = ib.placeOrder(contract, order)
        order_id = trade.order.orderId

        # Track order submission metrics
        metrics = get_metrics()
        metrics.inc_orders_submitted(contract.symbol, order.action)
        metrics.set_active_orders(len(self._active_orders) + 1)

        logger.info(
            "Order submitted",
            order_id=order_id,
            symbol=contract.symbol,
            action=order.action,
            quantity=order.totalQuantity,
            order_type=order.orderType,
        )

        # Add to tracking
        order_state = self._add_order(trade)

        # Create an event to signal when order leaves PendingSubmit
        acknowledged_event = asyncio.Event()

        def on_status_change(trade_update: "Trade") -> None:
            """Callback to check if order has been acknowledged."""
            if trade_update.order.orderId != order_id:
                return

            status = trade_update.orderStatus.status
            if status != "PendingSubmit":
                acknowledged_event.set()

        # Register temporary handler for this specific order
        ib.orderStatusEvent += on_status_change

        try:
            # Wait for acknowledgement with timeout
            try:
                await asyncio.wait_for(
                    acknowledged_event.wait(),
                    timeout=self._pending_submit_timeout,
                )

                logger.info(
                    "Order acknowledged by IBKR",
                    order_id=order_id,
                    status=trade.orderStatus.status,
                )

                return trade

            except asyncio.TimeoutError:
                # Order stuck in PendingSubmit - cancel it
                logger.warning(
                    "Order timeout in PendingSubmit state, cancelling",
                    order_id=order_id,
                    timeout_seconds=self._pending_submit_timeout,
                )

                try:
                    ib.cancelOrder(order)
                    # Give IBKR a moment to process the cancellation
                    await asyncio.sleep(0.5)
                except Exception as cancel_error:
                    logger.error(
                        "Failed to cancel timed out order",
                        order_id=order_id,
                        error=str(cancel_error),
                    )

                # Remove from tracking
                self._remove_order(order_id, reason="timeout")

                raise OrderTimeoutError(order_id, self._pending_submit_timeout)

        finally:
            # Unregister the temporary handler
            ib.orderStatusEvent -= on_status_change

    # =========================================================================
    # State Reconciliation
    # =========================================================================

    async def reconcile_state(self) -> None:
        """
        Reconcile local order state with IBKR source of truth.

        Calls ib.reqOpenOrders() to get the current state from IBKR and
        compares it with the local _active_orders tracking. Logs STATE DRIFT
        warnings for any mismatches and updates local state to match IBKR.

        This method is called periodically by the reconciliation background task.
        """
        if not self._connection.is_connected:
            logger.debug("Skipping reconciliation - not connected")
            return

        ib = self._get_ib()

        logger.debug("Starting order state reconciliation...")

        try:
            # Request open orders from IBKR (source of truth)
            ib.reqOpenOrders()
            # Give IBKR time to respond
            await asyncio.sleep(0.5)

            # Get current open trades from IBKR
            ibkr_trades = ib.openTrades()
            ibkr_order_ids = {trade.order.orderId for trade in ibkr_trades}

            # Build lookup for IBKR trades
            ibkr_trade_map: dict[int, "Trade"] = {
                trade.order.orderId: trade for trade in ibkr_trades
            }

            # Check for state drift
            drift_detected = False

            # Check orders we think are active but IBKR doesn't have
            local_order_ids = set(self._active_orders.keys())
            missing_from_ibkr = local_order_ids - ibkr_order_ids

            for order_id in missing_from_ibkr:
                drift_detected = True
                local_state = self._active_orders[order_id]

                logger.warning(
                    "STATE DRIFT: Local order not found in IBKR",
                    order_id=order_id,
                    symbol=local_state.symbol,
                    local_status=local_state.status.name,
                    action="removing_from_local_tracking",
                )

                # Order is no longer in IBKR - likely filled/cancelled
                # Update local state to terminal and remove
                local_state.status = OrderStatus.INACTIVE
                local_state.last_updated = datetime.now(timezone.utc)
                self._remove_order(order_id, reason="state_drift_missing")

            # Check orders in IBKR that we're tracking for status mismatches
            for order_id, local_state in list(self._active_orders.items()):
                if order_id not in ibkr_trade_map:
                    continue

                ibkr_trade = ibkr_trade_map[order_id]
                ibkr_status = OrderStatus.from_ibkr_status(ibkr_trade.orderStatus.status)

                if local_state.status != ibkr_status:
                    drift_detected = True

                    logger.warning(
                        "STATE DRIFT: Order status mismatch",
                        order_id=order_id,
                        symbol=local_state.symbol,
                        local_status=local_state.status.name,
                        ibkr_status=ibkr_status.name,
                        action="updating_local_state",
                    )

                    # Update local state to match IBKR
                    local_state.update_from_trade(ibkr_trade)

                    # Remove if now terminal
                    if local_state.status.is_terminal():
                        self._remove_order(order_id, reason="state_drift_terminal")

                # Check fill quantity drift
                ibkr_filled = ibkr_trade.orderStatus.filled
                if abs(local_state.filled_quantity - ibkr_filled) > 0.001:
                    drift_detected = True

                    logger.warning(
                        "STATE DRIFT: Fill quantity mismatch",
                        order_id=order_id,
                        symbol=local_state.symbol,
                        local_filled=local_state.filled_quantity,
                        ibkr_filled=ibkr_filled,
                        action="updating_local_state",
                    )

                    local_state.filled_quantity = ibkr_filled
                    local_state.avg_fill_price = ibkr_trade.orderStatus.avgFillPrice
                    local_state.last_updated = datetime.now(timezone.utc)

            # Check for orders in IBKR that we don't have locally (optional tracking)
            new_in_ibkr = ibkr_order_ids - local_order_ids
            if new_in_ibkr:
                logger.debug(
                    "Orders in IBKR not tracked locally (may be from TWS/other clients)",
                    count=len(new_in_ibkr),
                    order_ids=list(new_in_ibkr)[:5],  # Log first 5
                )

            if drift_detected:
                logger.warning(
                    "State reconciliation completed with drift corrections",
                    local_orders=len(self._active_orders),
                    ibkr_orders=len(ibkr_trades),
                )
            else:
                logger.debug(
                    "State reconciliation completed - no drift detected",
                    local_orders=len(self._active_orders),
                    ibkr_orders=len(ibkr_trades),
                )

        except Exception as e:
            logger.error(
                "Error during state reconciliation",
                error=str(e),
            )

    async def _reconciliation_loop(self) -> None:
        """
        Background task that periodically reconciles order state.

        Runs reconcile_state() every reconciliation_interval seconds.
        """
        logger.info(
            "Reconciliation loop started",
            interval=self._reconciliation_interval,
        )

        while self._running:
            try:
                await asyncio.sleep(self._reconciliation_interval)

                if not self._running:
                    break

                await self.reconcile_state()

            except asyncio.CancelledError:
                logger.debug("Reconciliation loop cancelled")
                break
            except Exception as e:
                logger.error(
                    "Error in reconciliation loop",
                    error=str(e),
                )
                # Continue running despite errors
                await asyncio.sleep(self._reconciliation_interval)

        logger.info("Reconciliation loop terminated")

    # =========================================================================
    # Lifecycle Management
    # =========================================================================

    async def start(self) -> None:
        """
        Start the OrderExecutor.

        Registers event handlers and starts the background reconciliation task.
        Requires an active IBKR connection.

        Raises:
            ConnectionError: If not connected to IBKR.
        """
        if self._running:
            logger.warning("OrderExecutor already running")
            return

        self._connection.require_connection()
        self._running = True

        # Register event handlers
        self._register_event_handlers()

        # Start reconciliation background task
        self._reconciliation_task = asyncio.create_task(
            self._reconciliation_loop(),
            name="order_reconciliation",
        )

        logger.success(
            "OrderExecutor started",
            reconciliation_interval=self._reconciliation_interval,
            pending_submit_timeout=self._pending_submit_timeout,
        )

    async def stop(self) -> None:
        """
        Stop the OrderExecutor.

        Stops the reconciliation task and unregisters event handlers.
        Does not cancel or modify any open orders.
        """
        if not self._running:
            return

        logger.info("Stopping OrderExecutor...")
        self._running = False

        # Stop reconciliation task
        if self._reconciliation_task is not None and not self._reconciliation_task.done():
            self._reconciliation_task.cancel()
            try:
                await self._reconciliation_task
            except asyncio.CancelledError:
                pass

        self._reconciliation_task = None

        # Unregister event handlers
        self._unregister_event_handlers()

        logger.info(
            "OrderExecutor stopped",
            active_orders_remaining=len(self._active_orders),
        )

    async def __aenter__(self) -> "OrderExecutor":
        """Async context manager entry."""
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Async context manager exit."""
        await self.stop()

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def get_order_state(self, order_id: int) -> OrderState | None:
        """
        Get the state of a specific order.

        Args:
            order_id: The order ID to look up.

        Returns:
            OrderState if found, None otherwise.
        """
        return self._active_orders.get(order_id)

    async def cancel_order(self, order_id: int) -> bool:
        """
        Cancel an order by ID.

        Args:
            order_id: The order ID to cancel.

        Returns:
            True if cancel request was sent, False if order not found.
        """
        if order_id not in self._active_orders:
            logger.warning(
                "Cannot cancel - order not in tracking",
                order_id=order_id,
            )
            return False

        state = self._active_orders[order_id]

        if state.status.is_terminal():
            logger.warning(
                "Cannot cancel - order already in terminal state",
                order_id=order_id,
                status=state.status.name,
            )
            return False

        try:
            ib = self._get_ib()

            # Find the trade object
            for trade in ib.openTrades():
                if trade.order.orderId == order_id:
                    ib.cancelOrder(trade.order)
                    logger.info(
                        "Cancel request sent",
                        order_id=order_id,
                        symbol=state.symbol,
                    )
                    return True

            # Order not found in IBKR open trades
            logger.warning(
                "Order not found in IBKR open trades",
                order_id=order_id,
            )
            return False

        except Exception as e:
            logger.error(
                "Error cancelling order",
                order_id=order_id,
                error=str(e),
            )
            return False

    async def cancel_all_orders(self) -> int:
        """
        Cancel all tracked orders.

        Returns:
            Number of cancel requests sent.
        """
        cancelled_count = 0

        for order_id in list(self._active_orders.keys()):
            if await self.cancel_order(order_id):
                cancelled_count += 1

        logger.info(
            "Cancel all orders completed",
            cancelled_count=cancelled_count,
            total_tracked=len(self._active_orders),
        )

        return cancelled_count

    # =========================================================================
    # IExecutionHandler Interface Implementation
    # =========================================================================

    async def execute_order(self, order: OrderEvent) -> ExecutionResult:
        """
        Execute an order through the broker.

        Implements the IExecutionHandler interface. Converts the OrderEvent
        to broker-specific format, submits, and returns result.

        Args:
            order: The order to execute.

        Returns:
            ExecutionResult indicating success/failure of submission.

        Raises:
            ConnectionError: If not connected to the broker.
        """
        self._connection.require_connection()

        try:
            # Import here to avoid circular imports
            from ib_insync import LimitOrder, MarketOrder, Stock, StopOrder

            # Create contract
            contract = Stock(order.symbol, "SMART", "USD")

            # Create order based on type
            action = order.action.value  # "BUY" or "SELL"

            if order.order_type == OrderType.MARKET:
                ib_order = MarketOrder(action, order.quantity)
            elif order.order_type == OrderType.LIMIT:
                if order.limit_price is None:
                    return ExecutionResult(
                        success=False,
                        symbol=order.symbol,
                        action=order.action,
                        quantity=order.quantity,
                        error_message="Limit price required for LIMIT orders",
                    )
                ib_order = LimitOrder(action, order.quantity, order.limit_price)
            elif order.order_type == OrderType.STOP:
                if order.stop_price is None:
                    return ExecutionResult(
                        success=False,
                        symbol=order.symbol,
                        action=order.action,
                        quantity=order.quantity,
                        error_message="Stop price required for STOP orders",
                    )
                ib_order = StopOrder(action, order.quantity, order.stop_price)
            else:
                return ExecutionResult(
                    success=False,
                    symbol=order.symbol,
                    action=order.action,
                    quantity=order.quantity,
                    error_message=f"Unsupported order type: {order.order_type}",
                )

            # Submit order using reliable submission
            trade = await self.submit_order_reliable(contract, ib_order)

            return ExecutionResult(
                success=True,
                order_id=trade.order.orderId,
                symbol=order.symbol,
                action=order.action,
                quantity=order.quantity,
                filled_quantity=trade.orderStatus.filled,
                avg_fill_price=trade.orderStatus.avgFillPrice,
            )

        except OrderTimeoutError as e:
            logger.error(f"Order timeout: {e}")
            return ExecutionResult(
                success=False,
                symbol=order.symbol,
                action=order.action,
                quantity=order.quantity,
                error_message=str(e),
            )
        except Exception as e:
            logger.error(f"Order execution failed: {e}")
            return ExecutionResult(
                success=False,
                symbol=order.symbol,
                action=order.action,
                quantity=order.quantity,
                error_message=str(e),
            )

    def get_order_status(self, order_id: int) -> ExecutionResult | None:
        """
        Get the current status of an order.

        Implements the IExecutionHandler interface.

        Args:
            order_id: The broker order ID.

        Returns:
            ExecutionResult with current status, or None if not found.
        """
        state = self._active_orders.get(order_id)
        if state is None:
            return None

        return ExecutionResult(
            success=state.status.is_terminal() and state.status == OrderStatus.FILLED,
            order_id=order_id,
            symbol=state.symbol,
            action=OrderAction.BUY if state.action == "BUY" else OrderAction.SELL,
            quantity=int(state.quantity),
            filled_quantity=state.filled_quantity,
            avg_fill_price=state.avg_fill_price,
            timestamp=state.last_updated,
        )

