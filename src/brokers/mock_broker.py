"""
Mock IBKR broker for shadow/validation testing.

Provides a MockIBKR class that mimics the ib_insync.IB interface
with simulated slippage and latency for realistic order execution testing.

Usage:
    Set TRADING_MODE=SHADOW to use MockIBKR instead of real IBKR connection.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Callable

from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Coroutine


class MockOrderStatus(Enum):
    """Mock order status states."""

    PENDING_SUBMIT = auto()
    SUBMITTED = auto()
    FILLED = auto()
    CANCELLED = auto()


@dataclass
class MockOrderStatusInfo:
    """Mock order status information matching ib_insync OrderStatus."""

    status: str = "PendingSubmit"
    filled: float = 0.0
    remaining: float = 0.0
    avgFillPrice: float = 0.0
    permId: int = 0
    parentId: int = 0
    lastFillPrice: float = 0.0
    clientId: int = 0
    whyHeld: str = ""
    mktCapPrice: float = 0.0


@dataclass
class MockContract:
    """Mock contract matching ib_insync Contract interface."""

    symbol: str = ""
    secType: str = "STK"
    exchange: str = "SMART"
    currency: str = "USD"
    conId: int = 0
    localSymbol: str = ""
    primaryExchange: str = ""
    tradingClass: str = ""

    def __post_init__(self) -> None:
        """Generate conId if not set."""
        if self.conId == 0:
            self.conId = hash(self.symbol) % 1000000


@dataclass
class MockOrder:
    """Mock order matching ib_insync Order interface."""

    orderId: int = 0
    clientId: int = 0
    permId: int = 0
    action: str = "BUY"  # BUY or SELL
    totalQuantity: float = 0.0
    orderType: str = "MKT"  # MKT, LMT, STP, etc.
    lmtPrice: float = 0.0
    auxPrice: float = 0.0
    tif: str = "DAY"  # Time in force: DAY, GTC, IOC, etc.
    outsideRth: bool = False
    account: str = ""


@dataclass
class MockTrade:
    """Mock trade matching ib_insync Trade interface."""

    contract: MockContract = field(default_factory=MockContract)
    order: MockOrder = field(default_factory=MockOrder)
    orderStatus: MockOrderStatusInfo = field(default_factory=MockOrderStatusInfo)
    fills: list[Any] = field(default_factory=list)
    log: list[Any] = field(default_factory=list)


@dataclass
class MockTicker:
    """Mock ticker for market data matching ib_insync Ticker interface."""

    contract: MockContract | None = None
    time: datetime | None = None
    bid: float | None = None
    bidSize: float | None = None
    ask: float | None = None
    askSize: float | None = None
    last: float | None = None
    lastSize: float | None = None
    volume: float | None = None
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    exchange: str = "SMART"


class MockIBKR:
    """
    Mock IBKR broker that simulates order execution with slippage and latency.

    Mimics the ib_insync.IB interface for key methods:
    - placeOrder(): Submit orders with simulated slippage and latency
    - cancelOrder(): Cancel pending orders
    - reqOpenOrders(): Get list of open orders
    - reqMktData(): Subscribe to simulated market data
    - openTrades(): Get active trades

    Slippage Model:
        When placeOrder is called, the fill price is adjusted by ±0.01% (0.0001)
        to simulate worse execution than the market price.

    Latency Model:
        A 200ms delay (asyncio.sleep(0.2)) is applied before confirming fills.

    Attributes:
        connected: Connection status flag.
        market_prices: Current simulated market prices by symbol.
        slippage_bps: Slippage in basis points (default: 1 bp = 0.0001).
        latency_seconds: Simulated execution latency (default: 0.2s).

    Example:
        >>> mock = MockIBKR()
        >>> await mock.connectAsync()
        >>> contract = MockContract(symbol="AAPL")
        >>> order = MockOrder(action="BUY", totalQuantity=100)
        >>> trade = mock.placeOrder(contract, order)
    """

    # Default slippage: 1 basis point (0.01%)
    DEFAULT_SLIPPAGE_BPS: float = 1.0  # 0.0001

    # Default latency: 200ms
    DEFAULT_LATENCY_SECONDS: float = 0.2

    def __init__(
        self,
        *,
        slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
        latency_seconds: float = DEFAULT_LATENCY_SECONDS,
    ) -> None:
        """
        Initialize the MockIBKR broker.

        Args:
            slippage_bps: Slippage in basis points (1 bp = 0.0001).
            latency_seconds: Simulated execution latency in seconds.
        """
        self._connected = False
        self._client_id = 0
        self._account = "DU_MOCK_ACCOUNT"

        # Order tracking
        self._next_order_id = 1
        self._next_perm_id = 100000
        self._trades: dict[int, MockTrade] = {}
        self._pending_fills: dict[int, asyncio.Task[None]] = {}

        # Market data
        self._market_prices: dict[str, float] = {}
        self._tickers: dict[str, MockTicker] = {}

        # Simulation parameters
        self._slippage_bps = slippage_bps
        self._latency_seconds = latency_seconds

        # Event callbacks (mimicking ib_insync events)
        self._order_status_handlers: list[Callable[[MockTrade], None]] = []
        self._pending_tickers_handlers: list[Callable[[set[MockTicker]], None]] = []
        self._connected_handlers: list[Callable[[], None]] = []
        self._disconnected_handlers: list[Callable[[], None]] = []
        self._error_handlers: list[Callable[[int, int, str, MockContract | None], None]] = []

        # Market data simulation task
        self._market_data_task: asyncio.Task[None] | None = None

        logger.info(
            "MockIBKR initialized",
            slippage_bps=slippage_bps,
            latency_seconds=latency_seconds,
        )

    # =========================================================================
    # Event Properties (mimicking ib_insync event interface)
    # =========================================================================

    @property
    def orderStatusEvent(self) -> "_EventProxy":
        """Order status event handler."""
        return _EventProxy(self._order_status_handlers)

    @property
    def pendingTickersEvent(self) -> "_EventProxy":
        """Pending tickers event handler."""
        return _EventProxy(self._pending_tickers_handlers)

    @property
    def connectedEvent(self) -> "_EventProxy":
        """Connected event handler."""
        return _EventProxy(self._connected_handlers)

    @property
    def disconnectedEvent(self) -> "_EventProxy":
        """Disconnected event handler."""
        return _EventProxy(self._disconnected_handlers)

    @property
    def errorEvent(self) -> "_EventProxy":
        """Error event handler."""
        return _EventProxy(self._error_handlers)

    # =========================================================================
    # Connection Methods
    # =========================================================================

    def isConnected(self) -> bool:
        """Check if connected to mock broker."""
        return self._connected

    async def connectAsync(
        self,
        host: str = "127.0.0.1",
        port: int = 7497,
        clientId: int = 1,
        timeout: float = 20.0,
        readonly: bool = False,
        account: str = "",
    ) -> None:
        """
        Simulate async connection to IBKR.

        Args:
            host: Ignored for mock.
            port: Ignored for mock.
            clientId: Client ID for this connection.
            timeout: Ignored for mock.
            readonly: Ignored for mock.
            account: Account ID to use.
        """
        logger.info(
            "MockIBKR connecting",
            client_id=clientId,
            account=account or self._account,
        )

        # Simulate connection delay
        await asyncio.sleep(0.1)

        self._connected = True
        self._client_id = clientId
        if account:
            self._account = account

        # Fire connected event
        for handler in self._connected_handlers:
            handler()

        logger.success("MockIBKR connected")

    def disconnect(self) -> None:
        """Disconnect from mock broker."""
        if self._connected:
            self._connected = False

            # Cancel any pending fill tasks
            for task in self._pending_fills.values():
                task.cancel()
            self._pending_fills.clear()

            # Stop market data simulation
            if self._market_data_task and not self._market_data_task.done():
                self._market_data_task.cancel()

            # Fire disconnected event
            for handler in self._disconnected_handlers:
                handler()

            logger.info("MockIBKR disconnected")

    def managedAccounts(self) -> list[str]:
        """Return list of managed accounts."""
        return [self._account]

    # =========================================================================
    # Market Data Methods
    # =========================================================================

    def set_market_price(self, symbol: str, price: float) -> None:
        """
        Set the current market price for a symbol.

        Args:
            symbol: Trading symbol.
            price: Current market price.
        """
        self._market_prices[symbol] = price

        # Update ticker if exists
        if symbol in self._tickers:
            ticker = self._tickers[symbol]
            spread = price * 0.0001  # 1 bp spread
            ticker.bid = price - spread
            ticker.ask = price + spread
            ticker.last = price
            ticker.time = datetime.now(timezone.utc)

        logger.debug(f"MockIBKR market price set: {symbol}=${price:.2f}")

    def get_market_price(self, symbol: str) -> float:
        """
        Get the current market price for a symbol.

        Args:
            symbol: Trading symbol.

        Returns:
            Current market price, or default if not set.
        """
        # Return set price or generate a reasonable default
        if symbol not in self._market_prices:
            # Generate pseudo-random price based on symbol hash
            base_price = 100.0 + (hash(symbol) % 400)
            self._market_prices[symbol] = base_price

        return self._market_prices[symbol]

    def reqMktData(
        self,
        contract: MockContract | Any,
        genericTickList: str = "",
        snapshot: bool = False,
        regulatorySnapshot: bool = False,
    ) -> MockTicker:
        """
        Request market data for a contract.

        Args:
            contract: Contract to request data for.
            genericTickList: Ignored for mock.
            snapshot: Ignored for mock.
            regulatorySnapshot: Ignored for mock.

        Returns:
            MockTicker with simulated market data.
        """
        symbol = contract.symbol if hasattr(contract, "symbol") else str(contract)

        # Create or get ticker
        if symbol not in self._tickers:
            price = self.get_market_price(symbol)
            spread = price * 0.0001

            ticker = MockTicker(
                contract=contract if isinstance(contract, MockContract) else MockContract(symbol=symbol),
                time=datetime.now(timezone.utc),
                bid=price - spread,
                bidSize=100.0,
                ask=price + spread,
                askSize=100.0,
                last=price,
                lastSize=50.0,
                volume=1000000.0,
            )
            self._tickers[symbol] = ticker

        logger.debug(f"MockIBKR market data requested: {symbol}")
        return self._tickers[symbol]

    def cancelMktData(self, contract: MockContract | Any) -> None:
        """
        Cancel market data subscription.

        Args:
            contract: Contract to cancel subscription for.
        """
        symbol = contract.symbol if hasattr(contract, "symbol") else str(contract)
        if symbol in self._tickers:
            del self._tickers[symbol]
        logger.debug(f"MockIBKR market data cancelled: {symbol}")

    async def _simulate_market_data(self) -> None:
        """Background task to simulate market data updates."""
        while self._connected:
            try:
                await asyncio.sleep(0.5)  # Update every 500ms

                if not self._tickers:
                    continue

                updated_tickers: set[MockTicker] = set()

                for symbol, ticker in self._tickers.items():
                    # Add small random price movement
                    current_price = self.get_market_price(symbol)
                    movement = current_price * random.uniform(-0.0002, 0.0002)
                    new_price = current_price + movement

                    self._market_prices[symbol] = new_price
                    spread = new_price * 0.0001

                    ticker.bid = new_price - spread
                    ticker.ask = new_price + spread
                    ticker.last = new_price
                    ticker.lastSize = float(random.randint(10, 200))
                    ticker.time = datetime.now(timezone.utc)

                    updated_tickers.add(ticker)

                # Fire pending tickers event
                if updated_tickers and self._pending_tickers_handlers:
                    for handler in self._pending_tickers_handlers:
                        try:
                            handler(updated_tickers)
                        except Exception as e:
                            logger.error(f"Error in pending tickers handler: {e}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in market data simulation: {e}")

    def start_market_data_simulation(self) -> None:
        """Start the background market data simulation task."""
        if self._market_data_task is None or self._market_data_task.done():
            self._market_data_task = asyncio.create_task(
                self._simulate_market_data(),
                name="mock_market_data",
            )
            logger.debug("MockIBKR market data simulation started")

    # =========================================================================
    # Order Methods
    # =========================================================================

    def _calculate_slippage_price(
        self,
        market_price: float,
        action: str,
    ) -> float:
        """
        Calculate fill price with slippage.

        For BUY orders: price * (1 + slippage) - worse execution (higher price)
        For SELL orders: price * (1 - slippage) - worse execution (lower price)

        Args:
            market_price: Current market price.
            action: BUY or SELL.

        Returns:
            Fill price with slippage applied.
        """
        slippage_factor = self._slippage_bps / 10000  # Convert bps to decimal

        if action.upper() == "BUY":
            # Buyer pays more (worse execution)
            return market_price * (1 + slippage_factor)
        else:
            # Seller receives less (worse execution)
            return market_price * (1 - slippage_factor)

    def placeOrder(
        self,
        contract: MockContract | Any,
        order: MockOrder | Any,
    ) -> MockTrade:
        """
        Place an order with simulated slippage and latency.

        The order is immediately accepted (PendingSubmit), then after
        latency_seconds delay, it is filled at market_price ± slippage.

        Args:
            contract: Contract to trade.
            order: Order specification.

        Returns:
            MockTrade object tracking the order.
        """
        # Extract contract info
        if isinstance(contract, MockContract):
            mock_contract = contract
        else:
            mock_contract = MockContract(
                symbol=getattr(contract, "symbol", "UNKNOWN"),
                secType=getattr(contract, "secType", "STK"),
                exchange=getattr(contract, "exchange", "SMART"),
                currency=getattr(contract, "currency", "USD"),
            )

        # Extract order info
        if isinstance(order, MockOrder):
            mock_order = order
        else:
            mock_order = MockOrder(
                orderId=getattr(order, "orderId", 0),
                action=getattr(order, "action", "BUY"),
                totalQuantity=getattr(order, "totalQuantity", 0),
                orderType=getattr(order, "orderType", "MKT"),
                lmtPrice=getattr(order, "lmtPrice", 0.0),
            )

        # Assign order ID if not set
        if mock_order.orderId == 0:
            mock_order.orderId = self._next_order_id
            self._next_order_id += 1

        # Create trade
        perm_id = self._next_perm_id
        self._next_perm_id += 1

        order_status = MockOrderStatusInfo(
            status="PendingSubmit",
            filled=0.0,
            remaining=mock_order.totalQuantity,
            avgFillPrice=0.0,
            permId=perm_id,
        )

        trade = MockTrade(
            contract=mock_contract,
            order=mock_order,
            orderStatus=order_status,
        )

        self._trades[mock_order.orderId] = trade

        logger.info(
            "MockIBKR order placed",
            order_id=mock_order.orderId,
            symbol=mock_contract.symbol,
            action=mock_order.action,
            quantity=mock_order.totalQuantity,
            order_type=mock_order.orderType,
        )

        # Fire initial order status event
        for handler in self._order_status_handlers:
            try:
                handler(trade)
            except Exception as e:
                logger.error(f"Error in order status handler: {e}")

        # Schedule async fill with latency
        fill_task = asyncio.create_task(
            self._simulate_fill(trade),
            name=f"mock_fill_{mock_order.orderId}",
        )
        self._pending_fills[mock_order.orderId] = fill_task

        return trade

    async def _simulate_fill(self, trade: MockTrade) -> None:
        """
        Simulate order fill with latency and slippage.

        Args:
            trade: Trade to fill.
        """
        order_id = trade.order.orderId
        symbol = trade.contract.symbol

        try:
            # Simulate latency
            await asyncio.sleep(self._latency_seconds)

            # Check if order was cancelled
            if order_id not in self._trades:
                return

            # Get market price and apply slippage
            market_price = self.get_market_price(symbol)
            fill_price = self._calculate_slippage_price(
                market_price,
                trade.order.action,
            )

            # Update to Submitted first
            trade.orderStatus.status = "Submitted"
            for handler in self._order_status_handlers:
                try:
                    handler(trade)
                except Exception as e:
                    logger.error(f"Error in order status handler: {e}")

            # Small delay before fill
            await asyncio.sleep(0.05)

            # Fill the order
            trade.orderStatus.status = "Filled"
            trade.orderStatus.filled = trade.order.totalQuantity
            trade.orderStatus.remaining = 0.0
            trade.orderStatus.avgFillPrice = fill_price
            trade.orderStatus.lastFillPrice = fill_price

            logger.info(
                "MockIBKR order filled",
                order_id=order_id,
                symbol=symbol,
                action=trade.order.action,
                quantity=trade.order.totalQuantity,
                market_price=market_price,
                fill_price=fill_price,
                slippage_bps=self._slippage_bps,
            )

            # Fire order status event
            for handler in self._order_status_handlers:
                try:
                    handler(trade)
                except Exception as e:
                    logger.error(f"Error in order status handler: {e}")

            # Remove from active trades (filled is terminal)
            if order_id in self._trades:
                del self._trades[order_id]

        except asyncio.CancelledError:
            logger.debug(f"MockIBKR fill simulation cancelled: order_id={order_id}")
        except Exception as e:
            logger.error(f"Error simulating fill: {e}")
        finally:
            # Clean up pending fill task reference
            self._pending_fills.pop(order_id, None)

    def cancelOrder(self, order: MockOrder | Any) -> None:
        """
        Cancel an order.

        Args:
            order: Order to cancel.
        """
        order_id = order.orderId if hasattr(order, "orderId") else int(order)

        if order_id in self._trades:
            trade = self._trades[order_id]

            # Cancel pending fill task
            if order_id in self._pending_fills:
                self._pending_fills[order_id].cancel()
                del self._pending_fills[order_id]

            # Update status
            trade.orderStatus.status = "Cancelled"
            trade.orderStatus.remaining = trade.order.totalQuantity - trade.orderStatus.filled

            logger.info(
                "MockIBKR order cancelled",
                order_id=order_id,
                symbol=trade.contract.symbol,
            )

            # Fire order status event
            for handler in self._order_status_handlers:
                try:
                    handler(trade)
                except Exception as e:
                    logger.error(f"Error in order status handler: {e}")

            # Remove from active trades
            del self._trades[order_id]
        else:
            logger.warning(f"MockIBKR cannot cancel - order not found: {order_id}")

    def reqOpenOrders(self) -> None:
        """Request refresh of open orders (fires order status events)."""
        logger.debug("MockIBKR reqOpenOrders called")

        # Fire order status event for all active trades
        for trade in self._trades.values():
            for handler in self._order_status_handlers:
                try:
                    handler(trade)
                except Exception as e:
                    logger.error(f"Error in order status handler: {e}")

    def openTrades(self) -> list[MockTrade]:
        """
        Get list of open/active trades.

        Returns:
            List of MockTrade objects for active orders.
        """
        return list(self._trades.values())

    def positions(self) -> list[Any]:
        """Return empty positions list for mock."""
        return []

    def accountSummary(self) -> list[Any]:
        """Return empty account summary for mock."""
        return []

    def portfolio(self, account: str = "") -> list[Any]:
        """Return empty portfolio for mock."""
        return []

    # =========================================================================
    # Contract Qualification
    # =========================================================================

    async def qualifyContractsAsync(self, *contracts: Any) -> list[Any]:
        """
        Qualify/validate contracts (mock always succeeds).

        Args:
            contracts: Contracts to qualify.

        Returns:
            Same contracts back (mock doesn't modify them).
        """
        # Mock implementation just returns the contracts as-is
        return list(contracts)


class _EventProxy:
    """
    Proxy class to mimic ib_insync event += and -= operators.

    Allows handlers to be added/removed using the familiar
    event += handler and event -= handler syntax.
    """

    def __init__(self, handlers: list[Callable[..., Any]]) -> None:
        """Initialize with reference to handlers list."""
        self._handlers = handlers

    def __iadd__(self, handler: Callable[..., Any]) -> "_EventProxy":
        """Add handler: event += handler."""
        if handler not in self._handlers:
            self._handlers.append(handler)
        return self

    def __isub__(self, handler: Callable[..., Any]) -> "_EventProxy":
        """Remove handler: event -= handler."""
        if handler in self._handlers:
            self._handlers.remove(handler)
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Call all handlers with given arguments."""
        for handler in self._handlers:
            try:
                handler(*args, **kwargs)
            except Exception as e:
                logger.error(f"Error in event handler: {e}")


class MockIBKRConnection:
    """
    Mock IBKR connection wrapper that mirrors IBKRConnection interface.

    Drop-in replacement for IBKRConnection when running in SHADOW mode.
    Uses MockIBKR internally instead of real ib_insync.IB.

    Example:
        >>> conn = MockIBKRConnection()
        >>> await conn.connect()
        >>> trade = await conn.place_order(contract, order)
    """

    def __init__(
        self,
        settings: Any = None,
        *,
        auto_reconnect: bool = True,
        slippage_bps: float = MockIBKR.DEFAULT_SLIPPAGE_BPS,
        latency_seconds: float = MockIBKR.DEFAULT_LATENCY_SECONDS,
    ) -> None:
        """
        Initialize mock IBKR connection.

        Args:
            settings: IBKRSettings (ignored for mock, uses defaults).
            auto_reconnect: Ignored for mock.
            slippage_bps: Slippage in basis points.
            latency_seconds: Simulated execution latency.
        """
        self._settings = settings
        self._mock_ib = MockIBKR(
            slippage_bps=slippage_bps,
            latency_seconds=latency_seconds,
        )

        # Connection state events (mimicking IBKRConnection)
        self._connected_event = asyncio.Event()
        self._disconnected_event = asyncio.Event()
        self._disconnected_event.set()

        logger.info(
            "MockIBKRConnection initialized",
            slippage_bps=slippage_bps,
            latency_seconds=latency_seconds,
        )

    @property
    def ib(self) -> MockIBKR:
        """Get the underlying MockIBKR instance."""
        return self._mock_ib

    @property
    def is_connected(self) -> bool:
        """Check if connected."""
        return self._mock_ib.isConnected()

    @property
    def connected_event(self) -> asyncio.Event:
        """Get connection ready event."""
        return self._connected_event

    @property
    def disconnected_event(self) -> asyncio.Event:
        """Get disconnection event."""
        return self._disconnected_event

    def require_connection(self) -> None:
        """Assert connection is active."""
        if not self.is_connected:
            raise ConnectionError("MockIBKR connection not available")

    async def connect(self) -> None:
        """Connect to mock broker."""
        await self._mock_ib.connectAsync(
            host=self._settings.host if self._settings else "127.0.0.1",
            port=self._settings.port if self._settings else 7497,
            clientId=self._settings.client_id if self._settings else 1,
            readonly=self._settings.readonly if self._settings else False,
            account=self._settings.account if self._settings else "",
        )

        self._connected_event.set()
        self._disconnected_event.clear()

        # Start market data simulation
        self._mock_ib.start_market_data_simulation()

    async def disconnect(self) -> None:
        """Disconnect from mock broker."""
        self._mock_ib.disconnect()
        self._connected_event.clear()
        self._disconnected_event.set()

    async def wait_for_connection(self, timeout: float | None = None) -> bool:
        """Wait for connection to become available."""
        try:
            await asyncio.wait_for(
                self._connected_event.wait(),
                timeout=timeout,
            )
            return True
        except asyncio.TimeoutError:
            return False

    async def qualify_contracts(self, *contracts: Any) -> list[Any]:
        """Qualify contracts (mock passes through)."""
        return await self._mock_ib.qualifyContractsAsync(*contracts)

    async def place_order(self, contract: Any, order: Any) -> MockTrade:
        """Place an order."""
        self.require_connection()
        return self._mock_ib.placeOrder(contract, order)

    async def cancel_order(self, order: Any) -> None:
        """Cancel an order."""
        self.require_connection()
        self._mock_ib.cancelOrder(order)

    async def get_open_orders(self) -> list[MockTrade]:
        """Get open orders."""
        self.require_connection()
        return self._mock_ib.openTrades()

    async def get_positions(self) -> list[Any]:
        """Get positions (empty for mock)."""
        self.require_connection()
        return self._mock_ib.positions()

    async def get_account_summary(self) -> list[Any]:
        """Get account summary (empty for mock)."""
        self.require_connection()
        return self._mock_ib.accountSummary()

    async def get_portfolio(self) -> list[Any]:
        """Get portfolio (empty for mock)."""
        self.require_connection()
        return self._mock_ib.portfolio()

    async def request_market_data(
        self,
        contract: Any,
        generic_tick_list: str = "",
        snapshot: bool = False,
        regulatory_snapshot: bool = False,
    ) -> MockTicker:
        """Request market data."""
        self.require_connection()
        return self._mock_ib.reqMktData(
            contract,
            genericTickList=generic_tick_list,
            snapshot=snapshot,
            regulatorySnapshot=regulatory_snapshot,
        )

    # Context manager support
    async def __aenter__(self) -> "MockIBKRConnection":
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

