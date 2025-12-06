"""
Backtesting engine that mimics IBKRConnection interface.

Reads historical tick data from TimescaleDB and replays it tick-by-tick
into a strategy engine. Simulates order execution with configurable latency.

The strategy must NOT be modified - it should be completely unaware whether
it is trading live or replaying historical data.

Example:
    >>> engine = BacktestEngine(
    ...     db_manager=db,
    ...     symbols=["AAPL", "MSFT"],
    ...     start_date=date(2024, 1, 1),
    ...     end_date=date(2024, 1, 31),
    ... )
    >>> await engine.connect()
    >>> 
    >>> # Register tick callback (same interface as live trading)
    >>> engine.on_tick = strategy.process_tick
    >>> 
    >>> # Run backtest
    >>> results = await engine.run_backtest()
    >>> results.save("backtest_results.json")
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from src.database import DatabaseManager


class BacktestOrderStatus(Enum):
    """Order status states for backtesting."""

    PENDING_SUBMIT = auto()
    SUBMITTED = auto()
    FILLED = auto()
    CANCELLED = auto()


@dataclass
class BacktestOrderStatusInfo:
    """Order status information matching ib_insync OrderStatus interface."""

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
class BacktestContract:
    """Contract representation matching ib_insync Contract interface."""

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
class BacktestOrder:
    """Order representation matching ib_insync Order interface."""

    orderId: int = 0
    clientId: int = 0
    permId: int = 0
    action: str = "BUY"  # BUY or SELL
    totalQuantity: float = 0.0
    orderType: str = "MKT"  # MKT, LMT, STP, etc.
    lmtPrice: float = 0.0
    auxPrice: float = 0.0
    tif: str = "DAY"  # Time in force
    outsideRth: bool = False
    account: str = ""


@dataclass
class BacktestTrade:
    """Trade representation matching ib_insync Trade interface."""

    contract: BacktestContract = field(default_factory=BacktestContract)
    order: BacktestOrder = field(default_factory=BacktestOrder)
    orderStatus: BacktestOrderStatusInfo = field(default_factory=BacktestOrderStatusInfo)
    fills: list[Any] = field(default_factory=list)
    log: list[Any] = field(default_factory=list)


@dataclass
class BacktestTicker:
    """Ticker for market data matching ib_insync Ticker interface."""

    contract: BacktestContract | None = None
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


@dataclass
class SimulatedTick:
    """
    A tick from historical data for replay.

    Compatible with the Tick interface expected by StrategyEngine.
    Provides both `time` and `timestamp` attributes for compatibility.
    """

    time: datetime
    symbol: str
    price: float
    size: int
    exchange: str

    @property
    def timestamp(self) -> datetime:
        """Alias for time to match StrategyEngine's Tick interface."""
        return self.time


class BacktestConfig(BaseModel):
    """Configuration for backtest execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Data range
    start_date: date = Field(..., description="Start date for backtest (inclusive)")
    end_date: date = Field(..., description="End date for backtest (inclusive)")

    # Symbols to backtest
    symbols: list[str] = Field(..., min_length=1, description="Trading symbols")

    # Simulation parameters
    order_latency_ms: float = Field(
        default=200.0,
        ge=0,
        description="Simulated order fill latency in milliseconds",
    )
    slippage_bps: float = Field(
        default=1.0,
        ge=0,
        description="Slippage in basis points (1 bp = 0.01%)",
    )

    # Initial capital
    initial_capital: float = Field(
        default=100000.0,
        gt=0,
        description="Initial capital for backtest",
    )

    # Output path
    results_path: str = Field(
        default="backtest_results.json",
        description="Path to save backtest results",
    )


class TradeRecord(BaseModel):
    """Record of a single executed trade."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime = Field(..., description="Execution timestamp")
    symbol: str = Field(..., description="Trading symbol")
    action: str = Field(..., description="BUY or SELL")
    quantity: float = Field(..., description="Quantity traded")
    price: float = Field(..., description="Execution price")
    commission: float = Field(default=0.0, description="Commission paid")
    pnl: float = Field(default=0.0, description="P&L for this trade (if closing)")
    order_id: int = Field(..., description="Order ID")


class BacktestResults(BaseModel):
    """Complete backtest results with performance metrics."""

    model_config = ConfigDict(extra="forbid")

    # Metadata
    start_date: date = Field(..., description="Backtest start date")
    end_date: date = Field(..., description="Backtest end date")
    symbols: list[str] = Field(..., description="Symbols traded")
    initial_capital: float = Field(..., description="Starting capital")

    # All trades
    trades: list[TradeRecord] = Field(default_factory=list, description="All executed trades")

    # Performance metrics
    total_trades: int = Field(default=0, description="Total number of trades")
    winning_trades: int = Field(default=0, description="Number of winning trades")
    losing_trades: int = Field(default=0, description="Number of losing trades")

    # Returns
    final_equity: float = Field(default=0.0, description="Final account equity")
    total_return: float = Field(default=0.0, description="Total return percentage")
    total_pnl: float = Field(default=0.0, description="Total P&L in currency")

    # Risk metrics
    max_drawdown: float = Field(default=0.0, description="Maximum drawdown percentage")
    max_drawdown_duration_days: int = Field(
        default=0,
        description="Maximum drawdown duration in days",
    )
    sharpe_ratio: float = Field(default=0.0, description="Sharpe ratio (annualized)")

    # Additional metrics
    win_rate: float = Field(default=0.0, description="Win rate percentage")
    avg_win: float = Field(default=0.0, description="Average winning trade")
    avg_loss: float = Field(default=0.0, description="Average losing trade")
    profit_factor: float = Field(default=0.0, description="Profit factor (gross profit / gross loss)")

    def save(self, path: str | Path | None = None) -> Path:
        """
        Save results to JSON file.

        Args:
            path: Output path. Uses default if None.

        Returns:
            Path to saved file.
        """
        output_path = Path(path) if path else Path("backtest_results.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to JSON-serializable format
        data = self.model_dump(mode="json")

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)

        logger.info(f"Backtest results saved to {output_path}")
        return output_path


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


class BacktestEngine:
    """
    Backtesting engine that mimics IBKRConnection interface.

    Reads historical tick data from TimescaleDB and replays it tick-by-tick.
    The strategy sees the same interface as live trading - it cannot tell
    whether it's processing live or historical data.

    Key Features:
        - IBKRConnection-compatible interface
        - Tick-by-tick historical data replay from TimescaleDB
        - Simulated order execution with configurable latency (default: 200ms)
        - Slippage simulation
        - Performance metrics calculation (max drawdown, Sharpe ratio)
        - JSON output of all trades and metrics

    Attributes:
        config: Backtest configuration.
        db_manager: Database manager for historical data access.
        current_time: Current simulated time during replay.
        equity_curve: List of (timestamp, equity) for metrics calculation.

    Example:
        >>> config = BacktestConfig(
        ...     start_date=date(2024, 1, 1),
        ...     end_date=date(2024, 1, 31),
        ...     symbols=["AAPL", "MSFT"],
        ... )
        >>> engine = BacktestEngine(db_manager=db, config=config)
        >>> await engine.connect()
        >>> 
        >>> # Register the same tick handler as live trading
        >>> engine.on_tick = strategy.process_tick
        >>> 
        >>> # Run the backtest
        >>> results = await engine.run_backtest()
        >>> print(f"Sharpe: {results.sharpe_ratio:.2f}")
        >>> results.save()
    """

    # Simulated latency for order fills (in simulated time)
    DEFAULT_ORDER_LATENCY_MS: float = 200.0

    # Default slippage in basis points
    DEFAULT_SLIPPAGE_BPS: float = 1.0

    def __init__(
        self,
        db_manager: "DatabaseManager",
        config: BacktestConfig,
    ) -> None:
        """
        Initialize the BacktestEngine.

        Args:
            db_manager: Database manager for historical data access.
            config: Backtest configuration.
        """
        self._db_manager = db_manager
        self._config = config

        # Connection state
        self._connected = False
        self._client_id = 1
        self._account = "BACKTEST_ACCOUNT"

        # Simulated time tracking
        self._current_time: datetime = datetime.now(timezone.utc)
        self._is_running = False

        # Order management
        self._next_order_id = 1
        self._next_perm_id = 100000
        self._trades: dict[int, BacktestTrade] = {}
        self._pending_orders: dict[int, tuple[datetime, BacktestTrade]] = {}  # fill_time -> trade

        # Market data
        self._current_prices: dict[str, float] = {}
        self._tickers: dict[str, BacktestTicker] = {}

        # Position tracking
        self._positions: dict[str, float] = {}  # symbol -> quantity
        self._position_costs: dict[str, float] = {}  # symbol -> avg cost basis

        # Portfolio tracking
        self._initial_capital = config.initial_capital
        self._cash = config.initial_capital
        self._equity_curve: list[tuple[datetime, float]] = []

        # Trade history for results
        self._executed_trades: list[TradeRecord] = []

        # Event callbacks (mimicking ib_insync events)
        self._order_status_handlers: list[Callable[[BacktestTrade], None]] = []
        self._pending_tickers_handlers: list[Callable[[set[BacktestTicker]], None]] = []
        self._connected_handlers: list[Callable[[], None]] = []
        self._disconnected_handlers: list[Callable[[], None]] = []
        self._error_handlers: list[Callable[[int, int, str, BacktestContract | None], None]] = []

        # Tick callback for strategy
        self._on_tick: Callable[[SimulatedTick], Awaitable[None]] | None = None

        # Connection state events (mimicking IBKRConnection)
        self._connected_event = asyncio.Event()
        self._disconnected_event = asyncio.Event()
        self._disconnected_event.set()

        logger.info(
            "BacktestEngine initialized",
            start_date=config.start_date,
            end_date=config.end_date,
            symbols=config.symbols,
            order_latency_ms=config.order_latency_ms,
            slippage_bps=config.slippage_bps,
            initial_capital=config.initial_capital,
        )

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def config(self) -> BacktestConfig:
        """Get backtest configuration."""
        return self._config

    @property
    def current_time(self) -> datetime:
        """Get current simulated time."""
        return self._current_time

    @property
    def on_tick(self) -> Callable[[SimulatedTick], Awaitable[None]] | None:
        """Get tick callback."""
        return self._on_tick

    @on_tick.setter
    def on_tick(self, callback: Callable[[SimulatedTick], Awaitable[None]] | None) -> None:
        """Set tick callback for strategy integration."""
        self._on_tick = callback

    @property
    def equity_curve(self) -> list[tuple[datetime, float]]:
        """Get equity curve for analysis."""
        return self._equity_curve.copy()

    # =========================================================================
    # Event Properties (mimicking ib_insync event interface)
    # =========================================================================

    @property
    def orderStatusEvent(self) -> _EventProxy:
        """Order status event handler."""
        return _EventProxy(self._order_status_handlers)

    @property
    def pendingTickersEvent(self) -> _EventProxy:
        """Pending tickers event handler."""
        return _EventProxy(self._pending_tickers_handlers)

    @property
    def connectedEvent(self) -> _EventProxy:
        """Connected event handler."""
        return _EventProxy(self._connected_handlers)

    @property
    def disconnectedEvent(self) -> _EventProxy:
        """Disconnected event handler."""
        return _EventProxy(self._disconnected_handlers)

    @property
    def errorEvent(self) -> _EventProxy:
        """Error event handler."""
        return _EventProxy(self._error_handlers)

    # =========================================================================
    # IBKRConnection Interface - Properties
    # =========================================================================

    @property
    def ib(self) -> "BacktestEngine":
        """Get the underlying IB instance (returns self for compatibility)."""
        return self

    @property
    def is_connected(self) -> bool:
        """Check if connected."""
        return self._connected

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
        if not self._connected:
            raise ConnectionError("BacktestEngine not connected")

    def isConnected(self) -> bool:
        """Check if connected (ib_insync IB interface)."""
        return self._connected

    def managedAccounts(self) -> list[str]:
        """Return list of managed accounts."""
        return [self._account]

    # =========================================================================
    # IBKRConnection Interface - Connection Methods
    # =========================================================================

    async def connect(self) -> None:
        """
        Connect to the backtest engine.

        Initializes database connection and prepares for replay.
        """
        if self._connected:
            logger.debug("BacktestEngine already connected")
            return

        logger.info("Connecting BacktestEngine...")

        # Ensure database is connected
        if not self._db_manager.is_connected:
            await self._db_manager.connect()

        self._connected = True
        self._connected_event.set()
        self._disconnected_event.clear()

        # Fire connected event
        for handler in self._connected_handlers:
            handler()

        logger.success("BacktestEngine connected")

    async def disconnect(self) -> None:
        """Disconnect from the backtest engine."""
        if not self._connected:
            return

        logger.info("Disconnecting BacktestEngine...")

        self._connected = False
        self._is_running = False
        self._connected_event.clear()
        self._disconnected_event.set()

        # Fire disconnected event
        for handler in self._disconnected_handlers:
            handler()

        logger.info("BacktestEngine disconnected")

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

    # Context manager support
    async def __aenter__(self) -> "BacktestEngine":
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
    # IBKRConnection Interface - Market Data Methods
    # =========================================================================

    def get_market_price(self, symbol: str) -> float:
        """
        Get current market price for a symbol.

        Args:
            symbol: Trading symbol.

        Returns:
            Current price from replay data.
        """
        return self._current_prices.get(symbol, 0.0)

    def set_market_price(self, symbol: str, price: float) -> None:
        """
        Set current market price (internal use during replay).

        Args:
            symbol: Trading symbol.
            price: New price.
        """
        self._current_prices[symbol] = price

        if symbol in self._tickers:
            ticker = self._tickers[symbol]
            spread = price * 0.0001
            ticker.bid = price - spread
            ticker.ask = price + spread
            ticker.last = price
            ticker.time = self._current_time

    def reqMktData(
        self,
        contract: BacktestContract | Any,
        genericTickList: str = "",
        snapshot: bool = False,
        regulatorySnapshot: bool = False,
    ) -> BacktestTicker:
        """
        Request market data for a contract.

        Args:
            contract: Contract to request data for.
            genericTickList: Ignored for backtest.
            snapshot: Ignored for backtest.
            regulatorySnapshot: Ignored for backtest.

        Returns:
            BacktestTicker with current market data.
        """
        symbol = contract.symbol if hasattr(contract, "symbol") else str(contract)

        if symbol not in self._tickers:
            price = self.get_market_price(symbol)
            spread = price * 0.0001 if price > 0 else 0.01

            ticker = BacktestTicker(
                contract=contract if isinstance(contract, BacktestContract) else BacktestContract(symbol=symbol),
                time=self._current_time,
                bid=price - spread if price > 0 else None,
                bidSize=100.0,
                ask=price + spread if price > 0 else None,
                askSize=100.0,
                last=price if price > 0 else None,
                lastSize=50.0,
                volume=0.0,
            )
            self._tickers[symbol] = ticker

        return self._tickers[symbol]

    async def request_market_data(
        self,
        contract: Any,
        generic_tick_list: str = "",
        snapshot: bool = False,
        regulatory_snapshot: bool = False,
    ) -> BacktestTicker:
        """Request market data (IBKRConnection interface)."""
        self.require_connection()
        return self.reqMktData(
            contract,
            genericTickList=generic_tick_list,
            snapshot=snapshot,
            regulatorySnapshot=regulatory_snapshot,
        )

    def cancelMktData(self, contract: BacktestContract | Any) -> None:
        """Cancel market data subscription."""
        symbol = contract.symbol if hasattr(contract, "symbol") else str(contract)
        if symbol in self._tickers:
            del self._tickers[symbol]

    # =========================================================================
    # IBKRConnection Interface - Order Methods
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
        """
        slippage_factor = self._config.slippage_bps / 10000

        if action.upper() == "BUY":
            return market_price * (1 + slippage_factor)
        else:
            return market_price * (1 - slippage_factor)

    def placeOrder(
        self,
        contract: BacktestContract | Any,
        order: BacktestOrder | Any,
    ) -> BacktestTrade:
        """
        Place an order with simulated latency.

        The order is immediately accepted (PendingSubmit), then filled after
        the configured latency (default: 200ms simulated time).

        Args:
            contract: Contract to trade.
            order: Order specification.

        Returns:
            BacktestTrade object tracking the order.
        """
        # Extract contract info
        if isinstance(contract, BacktestContract):
            bt_contract = contract
        else:
            bt_contract = BacktestContract(
                symbol=getattr(contract, "symbol", "UNKNOWN"),
                secType=getattr(contract, "secType", "STK"),
                exchange=getattr(contract, "exchange", "SMART"),
                currency=getattr(contract, "currency", "USD"),
            )

        # Extract order info
        if isinstance(order, BacktestOrder):
            bt_order = order
        else:
            bt_order = BacktestOrder(
                orderId=getattr(order, "orderId", 0),
                action=getattr(order, "action", "BUY"),
                totalQuantity=getattr(order, "totalQuantity", 0),
                orderType=getattr(order, "orderType", "MKT"),
                lmtPrice=getattr(order, "lmtPrice", 0.0),
            )

        # Assign order ID if not set
        if bt_order.orderId == 0:
            bt_order.orderId = self._next_order_id
            self._next_order_id += 1

        # Create trade
        perm_id = self._next_perm_id
        self._next_perm_id += 1

        order_status = BacktestOrderStatusInfo(
            status="PendingSubmit",
            filled=0.0,
            remaining=bt_order.totalQuantity,
            avgFillPrice=0.0,
            permId=perm_id,
        )

        trade = BacktestTrade(
            contract=bt_contract,
            order=bt_order,
            orderStatus=order_status,
        )

        self._trades[bt_order.orderId] = trade

        # Calculate fill time (current time + latency)
        fill_time = self._current_time + timedelta(milliseconds=self._config.order_latency_ms)
        self._pending_orders[bt_order.orderId] = (fill_time, trade)

        logger.debug(
            "Backtest order placed",
            order_id=bt_order.orderId,
            symbol=bt_contract.symbol,
            action=bt_order.action,
            quantity=bt_order.totalQuantity,
            current_time=self._current_time.isoformat(),
            fill_time=fill_time.isoformat(),
        )

        # Fire initial order status event
        for handler in self._order_status_handlers:
            try:
                handler(trade)
            except Exception as e:
                logger.error(f"Error in order status handler: {e}")

        return trade

    async def place_order(self, contract: Any, order: Any) -> BacktestTrade:
        """Place an order (IBKRConnection interface)."""
        self.require_connection()
        return self.placeOrder(contract, order)

    def cancelOrder(self, order: BacktestOrder | Any) -> None:
        """Cancel an order."""
        order_id = order.orderId if hasattr(order, "orderId") else int(order)

        if order_id in self._trades:
            trade = self._trades[order_id]

            # Remove from pending fills
            if order_id in self._pending_orders:
                del self._pending_orders[order_id]

            # Update status
            trade.orderStatus.status = "Cancelled"
            trade.orderStatus.remaining = trade.order.totalQuantity - trade.orderStatus.filled

            logger.debug(
                "Backtest order cancelled",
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
            logger.warning(f"Cannot cancel - order not found: {order_id}")

    async def cancel_order(self, order: Any) -> None:
        """Cancel an order (IBKRConnection interface)."""
        self.require_connection()
        self.cancelOrder(order)

    def reqOpenOrders(self) -> None:
        """Request refresh of open orders."""
        for trade in self._trades.values():
            for handler in self._order_status_handlers:
                try:
                    handler(trade)
                except Exception as e:
                    logger.error(f"Error in order status handler: {e}")

    def reqGlobalCancel(self) -> None:
        """Cancel all pending orders."""
        for order_id in list(self._trades.keys()):
            self.cancelOrder(BacktestOrder(orderId=order_id))

    def openTrades(self) -> list[BacktestTrade]:
        """Get list of open/active trades."""
        return list(self._trades.values())

    async def get_open_orders(self) -> list[BacktestTrade]:
        """Get open orders (IBKRConnection interface)."""
        self.require_connection()
        return self.openTrades()

    # =========================================================================
    # IBKRConnection Interface - Position/Account Methods
    # =========================================================================

    def positions(self) -> list[Any]:
        """Return current positions."""
        result = []
        for symbol, qty in self._positions.items():
            if abs(qty) > 0.001:
                result.append({
                    "symbol": symbol,
                    "position": qty,
                    "avgCost": self._position_costs.get(symbol, 0.0),
                })
        return result

    async def get_positions(self) -> list[Any]:
        """Get positions (IBKRConnection interface)."""
        self.require_connection()
        return self.positions()

    def accountSummary(self) -> list[Any]:
        """Return account summary."""
        equity = self._calculate_equity()
        return [
            {"tag": "NetLiquidation", "value": str(equity)},
            {"tag": "TotalCashValue", "value": str(self._cash)},
            {"tag": "UnrealizedPnL", "value": str(equity - self._cash)},
        ]

    async def get_account_summary(self) -> list[Any]:
        """Get account summary (IBKRConnection interface)."""
        self.require_connection()
        return self.accountSummary()

    def portfolio(self, account: str = "") -> list[Any]:
        """Return portfolio items."""
        result = []
        for symbol, qty in self._positions.items():
            if abs(qty) > 0.001:
                current_price = self.get_market_price(symbol)
                avg_cost = self._position_costs.get(symbol, 0.0)
                market_value = qty * current_price
                unrealized_pnl = (current_price - avg_cost) * qty

                result.append({
                    "symbol": symbol,
                    "position": qty,
                    "marketPrice": current_price,
                    "marketValue": market_value,
                    "averageCost": avg_cost,
                    "unrealizedPNL": unrealized_pnl,
                })
        return result

    async def get_portfolio(self) -> list[Any]:
        """Get portfolio (IBKRConnection interface)."""
        self.require_connection()
        return self.portfolio()

    async def qualify_contracts(self, *contracts: Any) -> list[Any]:
        """Qualify contracts (backtest passes through)."""
        return list(contracts)

    async def qualifyContractsAsync(self, *contracts: Any) -> list[Any]:
        """Qualify contracts async (ib_insync IB interface)."""
        return list(contracts)

    # =========================================================================
    # Internal Methods - Order Fill Processing
    # =========================================================================

    def _process_pending_fills(self) -> None:
        """Process any orders that should be filled at current time."""
        fills_to_process = []

        for order_id, (fill_time, trade) in list(self._pending_orders.items()):
            if self._current_time >= fill_time:
                fills_to_process.append((order_id, trade))

        for order_id, trade in fills_to_process:
            self._execute_fill(trade)
            del self._pending_orders[order_id]

    def _execute_fill(self, trade: BacktestTrade) -> None:
        """Execute a fill for a pending order."""
        symbol = trade.contract.symbol
        action = trade.order.action.upper()
        quantity = trade.order.totalQuantity

        # Get market price and apply slippage
        market_price = self.get_market_price(symbol)
        if market_price <= 0:
            logger.warning(f"No market price for {symbol}, skipping fill")
            return

        fill_price = self._calculate_slippage_price(market_price, action)

        # Update order status
        trade.orderStatus.status = "Filled"
        trade.orderStatus.filled = quantity
        trade.orderStatus.remaining = 0.0
        trade.orderStatus.avgFillPrice = fill_price
        trade.orderStatus.lastFillPrice = fill_price

        # Update positions and cash
        trade_value = quantity * fill_price
        pnl = 0.0

        if action == "BUY":
            # Calculate new average cost
            old_position = self._positions.get(symbol, 0.0)
            old_cost = self._position_costs.get(symbol, 0.0)

            if old_position >= 0:
                # Adding to long or opening long
                total_cost = (old_position * old_cost) + trade_value
                new_position = old_position + quantity
                self._position_costs[symbol] = total_cost / new_position if new_position > 0 else 0
            else:
                # Covering short
                if quantity <= abs(old_position):
                    # Partial cover
                    pnl = (old_cost - fill_price) * quantity
                    new_position = old_position + quantity
                else:
                    # Full cover and go long
                    cover_qty = abs(old_position)
                    pnl = (old_cost - fill_price) * cover_qty
                    long_qty = quantity - cover_qty
                    new_position = long_qty
                    self._position_costs[symbol] = fill_price

            self._positions[symbol] = new_position
            self._cash -= trade_value

        else:  # SELL
            old_position = self._positions.get(symbol, 0.0)
            old_cost = self._position_costs.get(symbol, 0.0)

            if old_position > 0:
                # Selling long position
                if quantity <= old_position:
                    # Partial or full close
                    pnl = (fill_price - old_cost) * quantity
                    new_position = old_position - quantity
                else:
                    # Close long and go short
                    close_qty = old_position
                    pnl = (fill_price - old_cost) * close_qty
                    short_qty = quantity - close_qty
                    new_position = -short_qty
                    self._position_costs[symbol] = fill_price
            else:
                # Opening or adding to short
                total_cost = (abs(old_position) * old_cost) + trade_value
                new_position = old_position - quantity
                self._position_costs[symbol] = total_cost / abs(new_position) if new_position < 0 else 0

            self._positions[symbol] = new_position
            self._cash += trade_value

        # Record the trade
        trade_record = TradeRecord(
            timestamp=self._current_time,
            symbol=symbol,
            action=action,
            quantity=quantity,
            price=fill_price,
            commission=0.0,  # Simplified - no commission
            pnl=pnl,
            order_id=trade.order.orderId,
        )
        self._executed_trades.append(trade_record)

        logger.info(
            "Backtest order filled",
            order_id=trade.order.orderId,
            symbol=symbol,
            action=action,
            quantity=quantity,
            fill_price=fill_price,
            pnl=pnl,
            time=self._current_time.isoformat(),
        )

        # Fire order status event
        for handler in self._order_status_handlers:
            try:
                handler(trade)
            except Exception as e:
                logger.error(f"Error in order status handler: {e}")

        # Remove from active trades (filled is terminal)
        if trade.order.orderId in self._trades:
            del self._trades[trade.order.orderId]

    def _calculate_equity(self) -> float:
        """Calculate current total equity."""
        equity = self._cash

        for symbol, qty in self._positions.items():
            if abs(qty) > 0.001:
                price = self.get_market_price(symbol)
                equity += qty * price

        return equity

    # =========================================================================
    # Data Loading
    # =========================================================================

    async def _load_ticks_for_day(self, day: date) -> list[SimulatedTick]:
        """
        Load tick data from TimescaleDB for a specific day.

        Args:
            day: The date to load data for.

        Returns:
            List of ticks sorted by time.
        """
        start_time = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
        end_time = datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)

        # Build symbols list for query
        symbols_list = ", ".join(f"'{s}'" for s in self._config.symbols)

        query = f"""
            SELECT time, symbol, price, size, exchange
            FROM market_ticks
            WHERE time >= $1
              AND time < $2
              AND symbol IN ({symbols_list})
            ORDER BY time ASC
        """

        rows = await self._db_manager.fetch(query, start_time, end_time)

        ticks = [
            SimulatedTick(
                time=row["time"],
                symbol=row["symbol"],
                price=float(row["price"]),
                size=int(row["size"]),
                exchange=row["exchange"],
            )
            for row in rows
        ]

        logger.debug(
            f"Loaded {len(ticks)} ticks for {day}",
            symbols=self._config.symbols,
        )

        return ticks

    # =========================================================================
    # Main Backtest Execution
    # =========================================================================

    async def run_backtest(self) -> BacktestResults:
        """
        Run the complete backtest simulation.

        Processes each day in the date range:
        1. Fetches tick data from TimescaleDB
        2. Replays ticks chronologically
        3. Processes pending order fills (with latency simulation)
        4. Calls the registered tick callback for strategy processing

        Returns:
            BacktestResults with all trades and performance metrics.

        Raises:
            ConnectionError: If not connected.
            ValueError: If no tick callback is registered.
        """
        self.require_connection()

        if self._on_tick is None:
            raise ValueError("No tick callback registered. Set engine.on_tick before running backtest.")

        self._is_running = True

        logger.info(
            "Starting backtest",
            start_date=self._config.start_date,
            end_date=self._config.end_date,
            symbols=self._config.symbols,
        )

        # Record initial equity
        self._equity_curve.append((
            datetime.combine(self._config.start_date, datetime.min.time(), tzinfo=timezone.utc),
            self._initial_capital,
        ))

        # Process each day
        current_day = self._config.start_date
        total_ticks_processed = 0

        while current_day <= self._config.end_date and self._is_running:
            # Load ticks for this day
            ticks = await self._load_ticks_for_day(current_day)

            if ticks:
                logger.debug(f"Processing {len(ticks)} ticks for {current_day}")

                # Process each tick
                for tick in ticks:
                    if not self._is_running:
                        break

                    # Advance simulated time
                    self._current_time = tick.time

                    # Update market prices
                    self.set_market_price(tick.symbol, tick.price)

                    # Process any pending order fills (latency simulation)
                    self._process_pending_fills()

                    # Call strategy tick handler
                    try:
                        await self._on_tick(tick)
                    except Exception as e:
                        logger.error(f"Error in tick callback: {e}")

                    total_ticks_processed += 1

                # Record end-of-day equity
                equity = self._calculate_equity()
                self._equity_curve.append((
                    datetime.combine(current_day, datetime.max.time(), tzinfo=timezone.utc),
                    equity,
                ))

            current_day += timedelta(days=1)

        # Process any remaining pending orders
        if self._pending_orders:
            # Advance time to fill remaining orders
            max_fill_time = max(ft for ft, _ in self._pending_orders.values())
            self._current_time = max_fill_time
            self._process_pending_fills()

        self._is_running = False

        logger.success(
            "Backtest completed",
            total_ticks=total_ticks_processed,
            total_trades=len(self._executed_trades),
        )

        # Calculate and return results
        results = self._calculate_results()

        # Save results to file
        results.save(self._config.results_path)

        return results

    def _calculate_results(self) -> BacktestResults:
        """Calculate comprehensive backtest results."""
        final_equity = self._calculate_equity()
        total_pnl = final_equity - self._initial_capital
        total_return = (total_pnl / self._initial_capital) * 100 if self._initial_capital > 0 else 0.0

        # Trade statistics
        total_trades = len(self._executed_trades)
        trade_pnls = [t.pnl for t in self._executed_trades if t.pnl != 0]
        winning_trades = sum(1 for pnl in trade_pnls if pnl > 0)
        losing_trades = sum(1 for pnl in trade_pnls if pnl < 0)

        # Win/loss averages
        wins = [pnl for pnl in trade_pnls if pnl > 0]
        losses = [pnl for pnl in trade_pnls if pnl < 0]
        avg_win = sum(wins) / len(wins) if wins else 0.0
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        win_rate = (winning_trades / len(trade_pnls) * 100) if trade_pnls else 0.0

        # Profit factor
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0

        # Calculate max drawdown
        max_drawdown, max_dd_duration = self._calculate_max_drawdown()

        # Calculate Sharpe ratio
        sharpe_ratio = self._calculate_sharpe_ratio()

        return BacktestResults(
            start_date=self._config.start_date,
            end_date=self._config.end_date,
            symbols=self._config.symbols,
            initial_capital=self._initial_capital,
            trades=self._executed_trades,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            final_equity=final_equity,
            total_return=total_return,
            total_pnl=total_pnl,
            max_drawdown=max_drawdown,
            max_drawdown_duration_days=max_dd_duration,
            sharpe_ratio=sharpe_ratio,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor if profit_factor != float("inf") else 0.0,
        )

    def _calculate_max_drawdown(self) -> tuple[float, int]:
        """
        Calculate maximum drawdown percentage and duration.

        Returns:
            Tuple of (max_drawdown_percentage, max_duration_days).
        """
        if len(self._equity_curve) < 2:
            return 0.0, 0

        max_equity = self._equity_curve[0][1]
        max_drawdown = 0.0
        max_duration = 0

        peak_time = self._equity_curve[0][0]
        current_dd_start: datetime | None = None

        for timestamp, equity in self._equity_curve:
            if equity >= max_equity:
                max_equity = equity
                peak_time = timestamp
                current_dd_start = None
            else:
                # In drawdown
                drawdown = ((max_equity - equity) / max_equity) * 100
                if drawdown > max_drawdown:
                    max_drawdown = drawdown

                if current_dd_start is None:
                    current_dd_start = peak_time

                duration = (timestamp - current_dd_start).days
                if duration > max_duration:
                    max_duration = duration

        return max_drawdown, max_duration

    def _calculate_sharpe_ratio(self, risk_free_rate: float = 0.0) -> float:
        """
        Calculate annualized Sharpe ratio.

        Uses daily returns from equity curve.

        Args:
            risk_free_rate: Annual risk-free rate (default: 0).

        Returns:
            Annualized Sharpe ratio.
        """
        if len(self._equity_curve) < 3:
            return 0.0

        # Calculate daily returns
        daily_returns = []
        for i in range(1, len(self._equity_curve)):
            prev_equity = self._equity_curve[i - 1][1]
            curr_equity = self._equity_curve[i][1]
            if prev_equity > 0:
                ret = (curr_equity - prev_equity) / prev_equity
                daily_returns.append(ret)

        if not daily_returns:
            return 0.0

        # Calculate average return and standard deviation
        avg_return = sum(daily_returns) / len(daily_returns)
        variance = sum((r - avg_return) ** 2 for r in daily_returns) / len(daily_returns)
        std_dev = math.sqrt(variance) if variance > 0 else 0.0

        if std_dev == 0:
            return 0.0

        # Daily risk-free rate
        daily_rf = risk_free_rate / 252

        # Annualized Sharpe ratio
        sharpe = ((avg_return - daily_rf) / std_dev) * math.sqrt(252)

        return sharpe

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def stop(self) -> None:
        """Stop the backtest execution."""
        self._is_running = False
        logger.info("Backtest stop requested")

