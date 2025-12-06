"""
Interactive Brokers connection wrapper with automatic reconnection.

Provides a robust, production-ready connection manager with:
- Continuous watchdog monitoring
- Exponential backoff reconnection
- Async event-based connection state signaling
- Thread-safe data query protection
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, TypeVar

from ib_insync import IB, Contract, Order, Trade
from loguru import logger

from src.config import IBKRSettings, get_settings

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine

T = TypeVar("T")


def _mask_account(account: str) -> str:
    """
    Mask account number for safe logging, showing only last 4 characters.

    Args:
        account: The account number to mask.

    Returns:
        Masked account string like '****5678'.
    """
    if not account or account == "N/A":
        return account
    if len(account) <= 4:
        return "****"
    return f"****{account[-4:]}"


def _mask_accounts(accounts: list[str] | None) -> str:
    """
    Mask a list of account numbers for safe logging.

    Args:
        accounts: List of account numbers.

    Returns:
        Comma-separated masked accounts or 'N/A'.
    """
    if not accounts:
        return "N/A"
    return ", ".join(_mask_account(acc) for acc in accounts)


class ConnectionState(Enum):
    """IBKR connection state enumeration."""

    DISCONNECTED = auto()
    CONNECTING = auto()
    CONNECTED = auto()
    RECONNECTING = auto()


class ConnectionError(Exception):
    """Raised when connection is not available for operations."""

    pass


class IBKRConnection:
    """
    Robust Interactive Brokers connection wrapper.

    Manages connection lifecycle with automatic reconnection,
    exponential backoff, and event-based state signaling.

    Attributes:
        ib: The underlying ib_insync IB instance.
        connected_event: Asyncio event signaling connection is live (green light).
        disconnected_event: Asyncio event signaling connection is dead (red light).

    Example:
        >>> async with IBKRConnection() as conn:
        ...     positions = await conn.get_positions()
        ...     print(positions)

        Or manual lifecycle management:
        >>> conn = IBKRConnection()
        >>> await conn.connect()
        >>> await conn.connected_event.wait()  # Wait for green light
        >>> positions = await conn.get_positions()
        >>> await conn.disconnect()
    """

    # Reconnection configuration
    WATCHDOG_INTERVAL: float = 5.0  # Check connection every 5 seconds
    BASE_BACKOFF: float = 2.0  # Initial backoff wait time
    MAX_BACKOFF: float = 300.0  # Maximum backoff (5 minutes)
    BACKOFF_MULTIPLIER: float = 2.0  # Exponential multiplier

    def __init__(
        self,
        settings: IBKRSettings | None = None,
        *,
        auto_reconnect: bool = True,
    ) -> None:
        """
        Initialize IBKR connection wrapper.

        Args:
            settings: IBKR connection settings. Uses app config if None.
            auto_reconnect: Enable automatic reconnection on disconnect.
        """
        self._settings = settings or get_settings().ibkr
        self._auto_reconnect = auto_reconnect

        # Core IB connection
        self._ib = IB()

        # Connection state management
        self._state = ConnectionState.DISCONNECTED
        self._current_backoff = self.BASE_BACKOFF
        self._reconnect_attempts = 0

        # Async events for signaling connection state
        self._connected_event = asyncio.Event()
        self._disconnected_event = asyncio.Event()
        self._disconnected_event.set()  # Start in disconnected state

        # Shutdown flag for clean termination
        self._shutdown_requested = False

        # Background tasks
        self._watchdog_task: asyncio.Task[None] | None = None

        # Register IB event handlers
        self._setup_event_handlers()

        logger.info(
            "IBKRConnection initialized",
            host=self._settings.host,
            port=self._settings.port,
            client_id=self._settings.client_id,
        )

    def _setup_event_handlers(self) -> None:
        """Register callbacks for ib_insync events."""
        self._ib.connectedEvent += self._on_connected
        self._ib.disconnectedEvent += self._on_disconnected
        self._ib.errorEvent += self._on_error

    def _on_connected(self) -> None:
        """Handle successful connection event."""
        self._set_state(ConnectionState.CONNECTED)
        self._reset_backoff()
        logger.success(
            "IBKR connection established",
            host=self._settings.host,
            port=self._settings.port,
            client_id=self._settings.client_id,
            account=_mask_accounts(self._ib.managedAccounts()) if self._ib.isConnected() else "N/A",
        )

    def _on_disconnected(self) -> None:
        """Handle disconnection event."""
        previous_state = self._state
        self._set_state(ConnectionState.DISCONNECTED)

        if previous_state == ConnectionState.CONNECTED:
            logger.warning(
                "IBKR connection lost unexpectedly",
                previous_state=previous_state.name,
                will_reconnect=self._auto_reconnect and not self._shutdown_requested,
            )

    def _on_error(
        self,
        reqId: int,
        errorCode: int,
        errorString: str,
        contract: Contract | None = None,
    ) -> None:
        """Handle IB error events."""
        # Connection-related errors
        connection_errors = {
            502: "Cannot connect to TWS",
            504: "Not connected",
            1100: "Connectivity lost",
            1101: "Connectivity restored (data lost)",
            1102: "Connectivity restored (data maintained)",
            2103: "Market data farm connection broken",
            2104: "Market data farm connection OK",
            2105: "Historical data farm connection broken",
            2106: "Historical data farm connection OK",
            2107: "Historical data farm connection inactive",
            2108: "Market data farm connection inactive",
            2110: "Connectivity between TWS and server lost",
        }

        if errorCode in connection_errors:
            if errorCode in (1101, 1102, 2104, 2106):
                logger.info(
                    "IBKR connectivity restored",
                    error_code=errorCode,
                    message=errorString,
                )
            else:
                logger.warning(
                    "IBKR connectivity issue",
                    error_code=errorCode,
                    message=errorString,
                    description=connection_errors.get(errorCode, "Unknown"),
                )
        elif errorCode >= 2000:
            # Warning messages
            logger.warning(
                "IBKR warning",
                req_id=reqId,
                error_code=errorCode,
                message=errorString,
            )
        elif errorCode >= 1000:
            # System messages
            logger.info(
                "IBKR system message",
                req_id=reqId,
                error_code=errorCode,
                message=errorString,
            )
        else:
            # Error messages
            logger.error(
                "IBKR error",
                req_id=reqId,
                error_code=errorCode,
                message=errorString,
                contract=str(contract) if contract else None,
            )

    def _set_state(self, new_state: ConnectionState) -> None:
        """
        Update connection state and signal events.

        Args:
            new_state: The new connection state.
        """
        old_state = self._state
        self._state = new_state

        if old_state != new_state:
            logger.info(
                "IBKR connection state changed",
                old_state=old_state.name,
                new_state=new_state.name,
            )

        # Update async events based on state
        if new_state == ConnectionState.CONNECTED:
            self._connected_event.set()
            self._disconnected_event.clear()
        else:
            self._connected_event.clear()
            self._disconnected_event.set()

    def _reset_backoff(self) -> None:
        """Reset exponential backoff to initial values."""
        self._current_backoff = self.BASE_BACKOFF
        self._reconnect_attempts = 0

    def _calculate_next_backoff(self) -> float:
        """
        Calculate next backoff delay with exponential increase.

        Returns:
            Next backoff delay in seconds.
        """
        backoff = self._current_backoff
        self._current_backoff = min(
            self._current_backoff * self.BACKOFF_MULTIPLIER,
            self.MAX_BACKOFF,
        )
        self._reconnect_attempts += 1
        return backoff

    @property
    def ib(self) -> IB:
        """Get the underlying IB instance."""
        return self._ib

    @property
    def state(self) -> ConnectionState:
        """Get current connection state."""
        return self._state

    @property
    def is_connected(self) -> bool:
        """Check if connection is active and ready."""
        return self._state == ConnectionState.CONNECTED and self._ib.isConnected()

    @property
    def connected_event(self) -> asyncio.Event:
        """
        Get the connection ready event (green light).

        Wait on this event to ensure connection is live before operations.
        """
        return self._connected_event

    @property
    def disconnected_event(self) -> asyncio.Event:
        """
        Get the disconnection event (red light).

        This event is set when connection is lost or unavailable.
        """
        return self._disconnected_event

    def require_connection(self) -> None:
        """
        Assert that connection is active.

        Raises:
            ConnectionError: If not connected.
        """
        if not self.is_connected:
            raise ConnectionError(
                f"IBKR connection not available. Current state: {self._state.name}"
            )

    async def connect(self) -> None:
        """
        Establish connection to IBKR TWS/Gateway.

        Starts the watchdog task for monitoring and auto-reconnection.

        Raises:
            ConnectionError: If connection fails after timeout.
        """
        if self._state == ConnectionState.CONNECTED and self._ib.isConnected():
            logger.debug("Already connected to IBKR")
            return

        self._shutdown_requested = False
        self._set_state(ConnectionState.CONNECTING)

        logger.info(
            "Connecting to IBKR",
            host=self._settings.host,
            port=self._settings.port,
            client_id=self._settings.client_id,
            readonly=self._settings.readonly,
        )

        try:
            await self._ib.connectAsync(
                host=self._settings.host,
                port=self._settings.port,
                clientId=self._settings.client_id,
                readonly=self._settings.readonly,
                account=self._settings.account or "",
                timeout=self._settings.timeout,
            )

            if self._ib.isConnected():
                self._set_state(ConnectionState.CONNECTED)
                self._reset_backoff()

                # Start watchdog if auto-reconnect is enabled
                if self._auto_reconnect:
                    self._start_watchdog()

                logger.success(
                    "Successfully connected to IBKR",
                    managed_accounts=_mask_accounts(self._ib.managedAccounts()),
                )
            else:
                self._set_state(ConnectionState.DISCONNECTED)
                raise ConnectionError("Connection established but IB reports not connected")

        except Exception as e:
            self._set_state(ConnectionState.DISCONNECTED)
            logger.error("Failed to connect to IBKR", error=str(e))
            raise ConnectionError(f"Failed to connect to IBKR: {e}") from e

    async def disconnect(self) -> None:
        """
        Gracefully disconnect from IBKR.

        Stops the watchdog task and cleanly closes the connection.
        """
        logger.info("Disconnecting from IBKR")
        self._shutdown_requested = True

        # Stop watchdog
        await self._stop_watchdog()

        # Disconnect IB
        if self._ib.isConnected():
            self._ib.disconnect()

        self._set_state(ConnectionState.DISCONNECTED)
        logger.info("Disconnected from IBKR")

    def _start_watchdog(self) -> None:
        """Start the watchdog background task."""
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(
                self._watchdog_loop(),
                name="ibkr_watchdog",
            )
            logger.debug("Watchdog task started")

    async def _stop_watchdog(self) -> None:
        """Stop the watchdog background task."""
        if self._watchdog_task is not None and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            logger.debug("Watchdog task stopped")
        self._watchdog_task = None

    async def _watchdog_loop(self) -> None:
        """
        Continuous monitoring loop that checks connection health.

        Checks ib.isConnected() every WATCHDOG_INTERVAL seconds.
        Triggers reconnection with exponential backoff if disconnected.
        """
        logger.info(
            "Watchdog loop started",
            interval=self.WATCHDOG_INTERVAL,
        )

        while not self._shutdown_requested:
            try:
                await asyncio.sleep(self.WATCHDOG_INTERVAL)

                if self._shutdown_requested:
                    break

                # Check connection health
                if not self._ib.isConnected():
                    if self._state == ConnectionState.CONNECTED:
                        logger.warning("Watchdog detected connection loss")
                        self._set_state(ConnectionState.DISCONNECTED)

                    # Attempt reconnection
                    await self._attempt_reconnect()
                else:
                    # Connection is healthy
                    if self._state != ConnectionState.CONNECTED:
                        self._set_state(ConnectionState.CONNECTED)
                        self._reset_backoff()

            except asyncio.CancelledError:
                logger.debug("Watchdog loop cancelled")
                break
            except Exception as e:
                logger.error("Watchdog loop error", error=str(e))
                await asyncio.sleep(self.WATCHDOG_INTERVAL)

        logger.info("Watchdog loop terminated")

    async def _attempt_reconnect(self) -> None:
        """
        Attempt to reconnect with exponential backoff.

        Waits for increasing intervals between attempts.
        """
        if self._shutdown_requested:
            return

        self._set_state(ConnectionState.RECONNECTING)
        backoff = self._calculate_next_backoff()

        logger.info(
            "Attempting reconnection",
            attempt=self._reconnect_attempts,
            backoff_seconds=backoff,
            next_backoff=min(backoff * self.BACKOFF_MULTIPLIER, self.MAX_BACKOFF),
        )

        # Wait for backoff period
        await asyncio.sleep(backoff)

        if self._shutdown_requested:
            return

        try:
            # Ensure clean state before reconnecting
            if self._ib.isConnected():
                self._ib.disconnect()

            await self._ib.connectAsync(
                host=self._settings.host,
                port=self._settings.port,
                clientId=self._settings.client_id,
                readonly=self._settings.readonly,
                account=self._settings.account or "",
                timeout=self._settings.timeout,
            )

            if self._ib.isConnected():
                self._set_state(ConnectionState.CONNECTED)
                self._reset_backoff()
                logger.success(
                    "Reconnection successful",
                    total_attempts=self._reconnect_attempts,
                )
            else:
                logger.warning("Reconnection attempt completed but not connected")

        except Exception as e:
            logger.warning(
                "Reconnection attempt failed",
                attempt=self._reconnect_attempts,
                error=str(e),
            )

    # =========================================================================
    # Context Manager Support
    # =========================================================================

    async def __aenter__(self) -> "IBKRConnection":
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

    # =========================================================================
    # Protected Query Methods (require active connection)
    # =========================================================================

    async def wait_for_connection(self, timeout: float | None = None) -> bool:
        """
        Wait for connection to become available.

        Args:
            timeout: Maximum time to wait in seconds. None for indefinite.

        Returns:
            True if connected, False if timeout reached.
        """
        try:
            await asyncio.wait_for(
                self._connected_event.wait(),
                timeout=timeout,
            )
            return True
        except asyncio.TimeoutError:
            return False

    @asynccontextmanager
    async def ensure_connected(self) -> AsyncIterator[IB]:
        """
        Context manager ensuring connection before operations.

        Yields:
            The IB instance for direct operations.

        Raises:
            ConnectionError: If not connected.

        Example:
            >>> async with conn.ensure_connected() as ib:
            ...     positions = ib.positions()
        """
        self.require_connection()
        try:
            yield self._ib
        finally:
            pass  # Connection state managed by watchdog

    async def get_positions(self) -> list[Any]:
        """
        Get current portfolio positions.

        Returns:
            List of Position objects.

        Raises:
            ConnectionError: If not connected.
        """
        self.require_connection()
        return self._ib.positions()

    async def get_account_summary(self) -> list[Any]:
        """
        Get account summary values.

        Returns:
            List of AccountValue objects.

        Raises:
            ConnectionError: If not connected.
        """
        self.require_connection()
        return self._ib.accountSummary()

    async def get_portfolio(self) -> list[Any]:
        """
        Get portfolio items with P&L.

        Returns:
            List of PortfolioItem objects.

        Raises:
            ConnectionError: If not connected.
        """
        self.require_connection()
        account = self._settings.account or (
            self._ib.managedAccounts()[0] if self._ib.managedAccounts() else ""
        )
        return self._ib.portfolio(account)

    async def qualify_contracts(self, *contracts: Contract) -> list[Contract]:
        """
        Qualify/validate contracts with IBKR.

        Args:
            contracts: Contract objects to qualify.

        Returns:
            List of qualified Contract objects.

        Raises:
            ConnectionError: If not connected.
        """
        self.require_connection()
        return await self._ib.qualifyContractsAsync(*contracts)

    async def request_market_data(
        self,
        contract: Contract,
        generic_tick_list: str = "",
        snapshot: bool = False,
        regulatory_snapshot: bool = False,
    ) -> Any:
        """
        Request market data for a contract.

        Args:
            contract: The contract to request data for.
            generic_tick_list: Comma-separated tick types.
            snapshot: Request snapshot data only.
            regulatory_snapshot: Request regulatory snapshot.

        Returns:
            Ticker object with market data.

        Raises:
            ConnectionError: If not connected.
        """
        self.require_connection()
        return self._ib.reqMktData(
            contract,
            genericTickList=generic_tick_list,
            snapshot=snapshot,
            regulatorySnapshot=regulatory_snapshot,
        )

    async def place_order(self, contract: Contract, order: Order) -> Trade:
        """
        Place an order.

        Args:
            contract: Contract to trade.
            order: Order specification.

        Returns:
            Trade object tracking the order.

        Raises:
            ConnectionError: If not connected.
        """
        self.require_connection()
        return self._ib.placeOrder(contract, order)

    async def cancel_order(self, order: Order) -> None:
        """
        Cancel an existing order.

        Args:
            order: Order to cancel.

        Raises:
            ConnectionError: If not connected.
        """
        self.require_connection()
        self._ib.cancelOrder(order)

    async def get_open_orders(self) -> list[Trade]:
        """
        Get all open orders.

        Returns:
            List of Trade objects for open orders.

        Raises:
            ConnectionError: If not connected.
        """
        self.require_connection()
        return self._ib.openTrades()

    async def request_historical_data(
        self,
        contract: Contract,
        end_date_time: str = "",
        duration_str: str = "1 D",
        bar_size_setting: str = "1 hour",
        what_to_show: str = "TRADES",
        use_rth: bool = True,
        format_date: int = 1,
    ) -> list[Any]:
        """
        Request historical bar data.

        Args:
            contract: Contract to request data for.
            end_date_time: End date/time (empty for now).
            duration_str: Duration string (e.g., "1 D", "1 W").
            bar_size_setting: Bar size (e.g., "1 hour", "1 day").
            what_to_show: Data type (TRADES, MIDPOINT, BID, ASK).
            use_rth: Use regular trading hours only.
            format_date: Date format (1=string, 2=unix).

        Returns:
            List of BarData objects.

        Raises:
            ConnectionError: If not connected.
        """
        self.require_connection()
        bars = await self._ib.reqHistoricalDataAsync(
            contract,
            endDateTime=end_date_time,
            durationStr=duration_str,
            barSizeSetting=bar_size_setting,
            whatToShow=what_to_show,
            useRTH=use_rth,
            formatDate=format_date,
        )
        return list(bars) if bars else []

