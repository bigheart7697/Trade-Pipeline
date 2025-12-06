"""
Risk management module with pre-trade validation and emergency controls.

Provides:
- Pre-trade order validation with configurable rules
- Emergency kill switch with order cancellation verification
- State persistence via Redis or local JSON file

Implements the IRiskManager interface from src.interfaces.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.interfaces import (
    ExecutionResult,
    IRiskManager,
    OrderAction,
    OrderEvent,
    OrderType,
    RejectedSignal,
    RejectionReason,
    SignalDirection,
    SignalEvent,
)
from src.metrics import get_metrics

if TYPE_CHECKING:
    from ib_insync import IB, Order


class RiskSettings(BaseSettings):
    """Risk management configuration settings."""

    model_config = SettingsConfigDict(
        env_prefix="RISK_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    max_order_size_usd: float = Field(
        default=5000.0,
        gt=0,
        description="Maximum order size in USD",
    )
    max_daily_loss_pct: float = Field(
        default=2.0,
        gt=0,
        le=100,
        description="Maximum daily loss as percentage of account equity",
    )
    market_open_time: str = Field(
        default="09:30",
        description="Market open time (HH:MM format, Eastern time)",
    )
    market_close_time: str = Field(
        default="15:55",
        description="Market close cutoff time (HH:MM format, Eastern time)",
    )
    kill_switch_timeout: float = Field(
        default=10.0,
        gt=0,
        description="Timeout for kill switch verification in seconds",
    )
    kill_switch_poll_interval: float = Field(
        default=1.0,
        gt=0,
        description="Polling interval for kill switch verification in seconds",
    )
    state_persistence_path: str = Field(
        default="data/risk_state.json",
        description="Path to risk state persistence file",
    )
    use_redis: bool = Field(
        default=False,
        description="Use Redis for state persistence instead of JSON file",
    )
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        description="Redis connection URL",
    )


class Portfolio(BaseModel):
    """
    Current portfolio state for risk calculations.

    Attributes:
        account_equity: Total account equity in USD.
        open_position_count: Number of open positions.
        unrealized_pnl: Current unrealized P&L.
        available_funds: Available funds for trading.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    account_equity: float = Field(
        ...,
        ge=0,
        description="Total account equity in USD",
    )
    open_position_count: int = Field(
        default=0,
        ge=0,
        description="Number of open positions",
    )
    unrealized_pnl: float = Field(
        default=0.0,
        description="Current unrealized P&L",
    )
    available_funds: float = Field(
        default=0.0,
        ge=0,
        description="Available funds for trading",
    )


class RiskState(BaseModel):
    """
    Persistent risk state tracking.

    Attributes:
        current_daily_pnl: Realized P&L for the current trading day.
        daily_pnl_date: Date of the current daily P&L tracking.
        open_position_count: Current number of open positions.
        last_updated: Timestamp of last state update.
    """

    model_config = ConfigDict(extra="forbid")

    current_daily_pnl: float = Field(
        default=0.0,
        description="Realized P&L for the current trading day",
    )
    daily_pnl_date: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        description="Date of the current daily P&L (YYYY-MM-DD format)",
    )
    open_position_count: int = Field(
        default=0,
        ge=0,
        description="Current number of open positions",
    )
    last_updated: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Timestamp of last state update",
    )


class OrderRejectionReason:
    """Constants for order rejection reasons (legacy - use RejectionReason enum)."""

    MAX_ORDER_SIZE = "ORDER_SIZE_EXCEEDS_LIMIT"
    DAILY_LOSS_LIMIT = "DAILY_LOSS_LIMIT_EXCEEDED"
    OUTSIDE_MARKET_HOURS = "OUTSIDE_MARKET_HOURS"


class RiskManager(IRiskManager):
    """
    Risk management controller with pre-trade validation and emergency controls.

    Maintains current risk state (daily PnL, position count) and provides:
    - Pre-trade order validation
    - Emergency kill switch with verification
    - State persistence via Redis or JSON file

    Example:
        >>> from ib_insync import IB
        >>> ib = IB()
        >>> risk_mgr = RiskManager(ib=ib)
        >>> await risk_mgr.load_state()
        >>> 
        >>> # Check if order is valid
        >>> portfolio = Portfolio(account_equity=100000)
        >>> if risk_mgr.check_order(order, price=150.0, portfolio=portfolio):
        ...     ib.placeOrder(contract, order)
        >>> 
        >>> # Emergency stop
        >>> await risk_mgr.emergency_stop()
    """

    def __init__(
        self,
        ib: IB,
        settings: RiskSettings | None = None,
    ) -> None:
        """
        Initialize the RiskManager.

        Args:
            ib: The ib_insync IB instance for order operations.
            settings: Risk management settings. Uses defaults if None.
        """
        self._ib = ib
        self._settings = settings or RiskSettings()
        self._state = RiskState()
        self._redis_client: Any = None
        self._portfolio: Portfolio | None = None

        # Position tracking
        # Maps symbol -> quantity (positive=long, negative=short)
        self._positions: dict[str, float] = {}
        # Maps symbol -> list of (price, quantity) tuples for FIFO accounting
        self._entry_prices: dict[str, list[tuple[float, float]]] = {}
        # Total realized P&L across all trades
        self._realized_pnl: float = 0.0

        # Parse market hours
        self._market_open = self._parse_time(self._settings.market_open_time)
        self._market_close = self._parse_time(self._settings.market_close_time)
        self._eastern_tz = ZoneInfo("America/New_York")

        logger.info(
            "RiskManager initialized",
            max_order_size_usd=self._settings.max_order_size_usd,
            max_daily_loss_pct=self._settings.max_daily_loss_pct,
            market_hours=f"{self._settings.market_open_time}-{self._settings.market_close_time}",
            persistence="redis" if self._settings.use_redis else "json",
        )

    @staticmethod
    def _parse_time(time_str: str) -> time:
        """Parse time string (HH:MM) to time object."""
        parts = time_str.split(":")
        return time(hour=int(parts[0]), minute=int(parts[1]))

    def _is_within_market_hours(self, timestamp: datetime) -> bool:
        """
        Check if a timestamp falls within market hours.

        Converts the timestamp to Eastern Time and compares against
        market open/close times. Handles daylight saving time correctly.

        Args:
            timestamp: The timestamp to check (should be timezone-aware).

        Returns:
            True if within market hours, False otherwise.
        """
        # Ensure timestamp is timezone-aware, default to UTC if naive
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)

        # Convert to Eastern Time
        eastern_time = timestamp.astimezone(self._eastern_tz)
        check_time = eastern_time.time()

        return self._market_open <= check_time <= self._market_close

    @property
    def current_daily_pnl(self) -> float:
        """Get current daily P&L."""
        return self._state.current_daily_pnl

    @property
    def open_position_count(self) -> int:
        """Get current open position count."""
        return self._state.open_position_count

    @property
    def state(self) -> RiskState:
        """Get current risk state."""
        return self._state

    def update_daily_pnl(self, pnl_change: float) -> None:
        """
        Update the daily P&L with a new trade result.

        Args:
            pnl_change: P&L change from a closed trade (positive or negative).
        """
        self._state.current_daily_pnl += pnl_change
        self._state.last_updated = datetime.now(timezone.utc).isoformat()

        # Update metrics gauge
        get_metrics().set_daily_pnl(self._state.current_daily_pnl)

        logger.info(
            "Daily P&L updated",
            pnl_change=pnl_change,
            current_daily_pnl=self._state.current_daily_pnl,
        )

    def update_position_count(self, count: int) -> None:
        """
        Update the open position count.

        Args:
            count: New position count.
        """
        self._state.open_position_count = count
        self._state.last_updated = datetime.now(timezone.utc).isoformat()
        logger.debug("Position count updated", count=count)

    def update_portfolio(self, portfolio: Portfolio) -> None:
        """
        Update the current portfolio state.

        This method should be called regularly to keep the risk manager
        informed of the current account equity for accurate daily loss
        calculations.

        Args:
            portfolio: Current portfolio state with account equity.
        """
        self._portfolio = portfolio
        logger.debug(
            "Portfolio updated",
            account_equity=portfolio.account_equity,
            open_positions=portfolio.open_position_count,
            unrealized_pnl=portfolio.unrealized_pnl,
        )

    @property
    def portfolio(self) -> Portfolio | None:
        """Get current portfolio state."""
        return self._portfolio

    def _check_daily_reset(self) -> None:
        """Reset daily P&L if it's a new trading day."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._state.daily_pnl_date != today:
            logger.info(
                "New trading day detected, resetting daily P&L",
                previous_date=self._state.daily_pnl_date,
                previous_pnl=self._state.current_daily_pnl,
                new_date=today,
            )
            self._state.current_daily_pnl = 0.0
            self._state.daily_pnl_date = today
            self._state.last_updated = datetime.now(timezone.utc).isoformat()

    # =========================================================================
    # Pre-Trade Validation
    # =========================================================================

    def check_order(
        self,
        order: Order,
        price: float,
        current_portfolio: Portfolio,
        *,
        timestamp: datetime | None = None,
    ) -> bool:
        """
        Validate an order against risk management rules.

        Performs three checks:
        1. Max Order Size: Reject if order.totalQuantity * price > $5,000
        2. Daily Loss Limit: Reject if current_daily_loss > 2% of account equity
        3. Market Hours: Reject if timestamp is outside 9:30 AM - 3:55 PM

        Args:
            order: The IB Order object to validate.
            price: Current price of the instrument.
            current_portfolio: Current portfolio state.
            timestamp: Time to check for market hours (defaults to now).

        Returns:
            True if the order passes all checks, False otherwise.

        Example:
            >>> portfolio = Portfolio(account_equity=100000)
            >>> is_valid = risk_mgr.check_order(order, price=150.0, portfolio=portfolio)
        """
        # Ensure daily P&L is reset if new day
        self._check_daily_reset()

        check_time = timestamp or datetime.now(timezone.utc)

        # Rule 1: Max Order Size
        order_value = order.totalQuantity * price
        if order_value > self._settings.max_order_size_usd:
            logger.warning(
                "Order rejected: exceeds max order size",
                reason=OrderRejectionReason.MAX_ORDER_SIZE,
                order_value=order_value,
                max_allowed=self._settings.max_order_size_usd,
                quantity=order.totalQuantity,
                price=price,
            )
            return False

        # Rule 2: Daily Loss Limit
        # Calculate current daily loss as percentage of equity
        if current_portfolio.account_equity > 0:
            daily_loss_pct = abs(min(0, self._state.current_daily_pnl)) / current_portfolio.account_equity * 100
            if daily_loss_pct > self._settings.max_daily_loss_pct:
                logger.warning(
                    "Order rejected: daily loss limit exceeded",
                    reason=OrderRejectionReason.DAILY_LOSS_LIMIT,
                    current_daily_pnl=self._state.current_daily_pnl,
                    daily_loss_pct=daily_loss_pct,
                    max_allowed_pct=self._settings.max_daily_loss_pct,
                    account_equity=current_portfolio.account_equity,
                )
                return False

        # Rule 3: Market Hours Check
        if not self._is_within_market_hours(check_time):
            eastern_time = check_time.astimezone(self._eastern_tz)
            logger.warning(
                "Order rejected: outside market hours",
                reason=OrderRejectionReason.OUTSIDE_MARKET_HOURS,
                current_time_utc=check_time.strftime("%H:%M:%S"),
                current_time_eastern=eastern_time.strftime("%H:%M:%S"),
                market_open=self._settings.market_open_time,
                market_close=self._settings.market_close_time,
            )
            return False

        eastern_time = check_time.astimezone(self._eastern_tz)
        logger.debug(
            "Order passed risk checks",
            order_value=order_value,
            daily_pnl=self._state.current_daily_pnl,
            check_time_eastern=eastern_time.strftime("%H:%M:%S"),
        )
        return True

    # =========================================================================
    # Kill Switch / Emergency Stop
    # =========================================================================

    async def emergency_stop(self) -> bool:
        """
        Emergency stop: Cancel all orders and verify cancellation.

        This method:
        1. Immediately calls ib.reqGlobalCancel() to cancel all pending orders
        2. Enters a verification loop checking ib.reqOpenOrders() every 1 second
        3. Returns True when the list of open orders is empty
        4. Logs a CRITICAL alert if orders remain after 10 seconds

        Returns:
            True if all orders were successfully cancelled, False if zombie orders remain.

        Example:
            >>> success = await risk_mgr.emergency_stop()
            >>> if not success:
            ...     # Manual intervention required
            ...     logger.critical("Failed to cancel all orders!")
        """
        logger.warning("=" * 60)
        logger.warning("EMERGENCY STOP TRIGGERED")
        logger.warning("=" * 60)

        # Immediately request global cancel
        logger.info("Requesting global order cancellation...")
        self._ib.reqGlobalCancel()

        # Verification loop
        elapsed = 0.0
        poll_interval = self._settings.kill_switch_poll_interval
        timeout = self._settings.kill_switch_timeout

        while elapsed < timeout:
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

            # Request and check open orders
            open_orders = self._ib.reqOpenOrders()
            # Give IB a moment to respond
            await asyncio.sleep(0.1)
            open_trades = self._ib.openTrades()

            order_count = len(open_trades)
            logger.info(
                "Kill switch verification",
                elapsed_seconds=elapsed,
                open_orders_count=order_count,
            )

            if order_count == 0:
                logger.success(
                    "EMERGENCY STOP COMPLETE: All orders cancelled successfully",
                    elapsed_seconds=elapsed,
                )
                return True

        # Timeout reached - zombie orders detected
        remaining_orders = self._ib.openTrades()
        logger.critical(
            "=" * 60,
        )
        logger.critical(
            "CRITICAL: ZOMBIE ORDER ALERT",
        )
        logger.critical(
            "Orders remain after emergency stop timeout",
        )
        logger.critical(
            f"Remaining orders: {len(remaining_orders)}",
        )
        for trade in remaining_orders:
            logger.critical(
                f"  - Order ID: {trade.order.orderId}, "
                f"Symbol: {trade.contract.symbol}, "
                f"Action: {trade.order.action}, "
                f"Qty: {trade.order.totalQuantity}, "
                f"Status: {trade.orderStatus.status}",
            )
        logger.critical(
            "=" * 60,
        )
        logger.critical(
            "MANUAL INTERVENTION REQUIRED",
        )
        logger.critical(
            "=" * 60,
        )

        return False

    # =========================================================================
    # State Persistence
    # =========================================================================

    async def load_state(self) -> None:
        """
        Load risk state from persistent storage.

        Loads from Redis if configured, otherwise from JSON file.
        If no state exists or it's from a previous day, starts fresh.
        """
        if self._settings.use_redis:
            await self._load_state_from_redis()
        else:
            self._load_state_from_json()

        # Check if we need to reset for a new day
        self._check_daily_reset()

        logger.info(
            "Risk state loaded",
            current_daily_pnl=self._state.current_daily_pnl,
            daily_pnl_date=self._state.daily_pnl_date,
            open_position_count=self._state.open_position_count,
            last_updated=self._state.last_updated,
        )

    async def save_state(self) -> None:
        """
        Save risk state to persistent storage.

        Saves to Redis if configured, otherwise to JSON file.
        """
        self._state.last_updated = datetime.now(timezone.utc).isoformat()

        if self._settings.use_redis:
            await self._save_state_to_redis()
        else:
            self._save_state_to_json()

        logger.debug(
            "Risk state saved",
            current_daily_pnl=self._state.current_daily_pnl,
        )

    def _load_state_from_json(self) -> None:
        """Load state from JSON file including position data."""
        state_path = Path(self._settings.state_persistence_path)

        if not state_path.exists():
            logger.info("No existing risk state file found, starting fresh")
            return

        try:
            with state_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            # Load risk state (backward compatible - handle both formats)
            if "risk_state" in data:
                self._state = RiskState(**data["risk_state"])
            else:
                # Old format - data is the risk state directly
                self._state = RiskState(**data)

            # Load position data if present
            if "positions" in data:
                self._positions = data["positions"]
            if "entry_prices" in data:
                # Convert lists back to tuples for entry prices
                self._entry_prices = {
                    symbol: [(price, qty) for price, qty in entries]
                    for symbol, entries in data["entry_prices"].items()
                }
            if "realized_pnl" in data:
                self._realized_pnl = data["realized_pnl"]

            logger.info(
                f"Loaded risk state from {state_path}",
                positions=len(self._positions),
                realized_pnl=self._realized_pnl,
            )
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse risk state file: {e}")
            logger.warning("Starting with fresh risk state")
        except Exception as e:
            logger.error(f"Failed to load risk state: {e}")
            logger.warning("Starting with fresh risk state")

    def _save_state_to_json(self) -> None:
        """Save state to JSON file including position data."""
        state_path = Path(self._settings.state_persistence_path)

        # Ensure directory exists
        state_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            # Create combined state with positions
            combined_state = {
                "risk_state": self._state.model_dump(),
                "positions": self._positions,
                "entry_prices": {
                    symbol: list(entries)
                    for symbol, entries in self._entry_prices.items()
                },
                "realized_pnl": self._realized_pnl,
            }
            with state_path.open("w", encoding="utf-8") as f:
                json.dump(combined_state, f, indent=2)
            logger.debug(
                f"Saved risk state to {state_path}",
                positions=len(self._positions),
                realized_pnl=self._realized_pnl,
            )
        except Exception as e:
            logger.error(f"Failed to save risk state to JSON: {e}")

    async def _load_state_from_redis(self) -> None:
        """Load state from Redis including position data."""
        try:
            import redis.asyncio as redis

            if self._redis_client is None:
                self._redis_client = redis.from_url(self._settings.redis_url)

            data = await self._redis_client.get("risk_state")
            if data:
                state_dict = json.loads(data)

                # Load risk state (backward compatible)
                if "risk_state" in state_dict:
                    self._state = RiskState(**state_dict["risk_state"])
                else:
                    self._state = RiskState(**state_dict)

                # Load position data if present
                if "positions" in state_dict:
                    self._positions = state_dict["positions"]
                if "entry_prices" in state_dict:
                    self._entry_prices = {
                        symbol: [(price, qty) for price, qty in entries]
                        for symbol, entries in state_dict["entry_prices"].items()
                    }
                if "realized_pnl" in state_dict:
                    self._realized_pnl = state_dict["realized_pnl"]

                logger.info(
                    "Loaded risk state from Redis",
                    positions=len(self._positions),
                    realized_pnl=self._realized_pnl,
                )
            else:
                logger.info("No existing risk state in Redis, starting fresh")
        except ImportError:
            logger.error("redis package not installed, falling back to JSON")
            self._load_state_from_json()
        except Exception as e:
            logger.error(f"Failed to load risk state from Redis: {e}")
            logger.warning("Starting with fresh risk state")

    async def _save_state_to_redis(self) -> None:
        """Save state to Redis including position data."""
        try:
            import redis.asyncio as redis

            if self._redis_client is None:
                self._redis_client = redis.from_url(self._settings.redis_url)

            # Create combined state with positions
            combined_state = {
                "risk_state": self._state.model_dump(),
                "positions": self._positions,
                "entry_prices": {
                    symbol: list(entries)
                    for symbol, entries in self._entry_prices.items()
                },
                "realized_pnl": self._realized_pnl,
            }
            state_json = json.dumps(combined_state)
            await self._redis_client.set("risk_state", state_json)
            # Set expiry to 48 hours (state is only relevant for current day anyway)
            await self._redis_client.expire("risk_state", 48 * 60 * 60)
            logger.debug(
                "Saved risk state to Redis",
                positions=len(self._positions),
                realized_pnl=self._realized_pnl,
            )
        except ImportError:
            logger.error("redis package not installed, falling back to JSON")
            self._save_state_to_json()
        except Exception as e:
            logger.error(f"Failed to save risk state to Redis: {e}")
            # Fall back to JSON
            self._save_state_to_json()

    # =========================================================================
    # IRiskManager Interface Implementation
    # =========================================================================

    def check_risk(
        self,
        signal: SignalEvent,
        current_price: float,
    ) -> OrderEvent | RejectedSignal:
        """
        Validate a trading signal against risk management rules.

        Implements the IRiskManager interface. Evaluates the signal
        against configured risk limits and either converts it to an
        OrderEvent or rejects it with a RejectedSignal.

        Args:
            signal: The trading signal to validate.
            current_price: Current market price for the symbol.

        Returns:
            OrderEvent if the signal passes all risk checks.
            RejectedSignal if the signal violates any risk rule.
        """
        # Ensure daily P&L is reset if new day
        self._check_daily_reset()

        timestamp = datetime.now(timezone.utc)

        # Calculate position size
        quantity = self.calculate_position_size(signal, current_price)
        order_value = quantity * current_price

        # Rule 1: Max Order Size
        if order_value > self._settings.max_order_size_usd:
            logger.warning(
                "Signal rejected: exceeds max order size",
                reason=RejectionReason.MAX_ORDER_SIZE_EXCEEDED.name,
                order_value=order_value,
                max_allowed=self._settings.max_order_size_usd,
                quantity=quantity,
                price=current_price,
            )
            # Track rejection metric
            get_metrics().inc_orders_rejected(RejectionReason.MAX_ORDER_SIZE_EXCEEDED.name)
            return RejectedSignal(
                signal=signal,
                reason=RejectionReason.MAX_ORDER_SIZE_EXCEEDED,
                timestamp=timestamp,
                details=f"Order value ${order_value:.2f} exceeds limit ${self._settings.max_order_size_usd:.2f}",
            )

        # Rule 2: Daily Loss Limit (requires portfolio context)
        if self._state.current_daily_pnl < 0:
            if self._portfolio is None:
                logger.warning(
                    "Portfolio not set - skipping daily loss limit check. "
                    "Call update_portfolio() to enable accurate risk validation.",
                )
            elif self._portfolio.account_equity > 0:
                daily_loss_pct = abs(self._state.current_daily_pnl) / self._portfolio.account_equity * 100
                if daily_loss_pct > self._settings.max_daily_loss_pct:
                    logger.warning(
                        "Signal rejected: daily loss limit exceeded",
                        reason=RejectionReason.DAILY_LOSS_LIMIT_EXCEEDED.name,
                        current_daily_pnl=self._state.current_daily_pnl,
                        daily_loss_pct=daily_loss_pct,
                        max_allowed_pct=self._settings.max_daily_loss_pct,
                        account_equity=self._portfolio.account_equity,
                    )
                    # Track rejection metric
                    get_metrics().inc_orders_rejected(RejectionReason.DAILY_LOSS_LIMIT_EXCEEDED.name)
                    return RejectedSignal(
                        signal=signal,
                        reason=RejectionReason.DAILY_LOSS_LIMIT_EXCEEDED,
                        timestamp=timestamp,
                        details=f"Daily loss {daily_loss_pct:.2f}% exceeds limit {self._settings.max_daily_loss_pct:.2f}%",
                    )

        # Rule 3: Market Hours Check
        if not self._is_within_market_hours(timestamp):
            eastern_time = timestamp.astimezone(self._eastern_tz)
            logger.warning(
                "Signal rejected: outside market hours",
                reason=RejectionReason.OUTSIDE_MARKET_HOURS.name,
                current_time_utc=timestamp.strftime("%H:%M:%S"),
                current_time_eastern=eastern_time.strftime("%H:%M:%S"),
                market_open=self._settings.market_open_time,
                market_close=self._settings.market_close_time,
            )
            # Track rejection metric
            get_metrics().inc_orders_rejected(RejectionReason.OUTSIDE_MARKET_HOURS.name)
            return RejectedSignal(
                signal=signal,
                reason=RejectionReason.OUTSIDE_MARKET_HOURS,
                timestamp=timestamp,
                details=f"Current time {eastern_time.strftime('%H:%M')} ET outside market hours",
            )

        # All checks passed - create OrderEvent
        action = OrderAction.BUY if signal.direction == SignalDirection.LONG else OrderAction.SELL

        logger.debug(
            "Signal passed risk checks",
            symbol=signal.symbol,
            direction=signal.direction.name,
            quantity=quantity,
            order_value=order_value,
        )

        return OrderEvent(
            symbol=signal.symbol,
            action=action,
            quantity=quantity,
            order_type=OrderType.MARKET,
            timestamp=timestamp,
            signal_id=f"{signal.strategy_id}_{signal.timestamp.isoformat()}",
            metadata={"signal_strength": signal.strength},
        )

    def calculate_position_size(
        self,
        signal: SignalEvent,
        current_price: float,
    ) -> int:
        """
        Calculate the appropriate position size for a signal.

        Uses the signal strength, current price, and risk parameters
        to determine the number of shares/contracts to trade.

        Args:
            signal: The trading signal.
            current_price: Current market price.

        Returns:
            Number of shares/contracts to trade (always positive).
        """
        if current_price <= 0:
            return 0

        # Calculate max shares based on max order size
        max_shares_by_value = int(self._settings.max_order_size_usd / current_price)

        # Apply signal strength as a scaling factor
        target_shares = int(max_shares_by_value * signal.strength)

        # Ensure at least 1 share if signal strength > 0
        return max(1, target_shares) if signal.strength > 0 else 0

    def update_on_fill(self, result: ExecutionResult) -> None:
        """
        Update risk state after an order fill.

        Called when an order is filled to update internal state
        including position tracking and P&L calculation using FIFO accounting.

        Args:
            result: The execution result.
        """
        if not result.success:
            return

        if result.filled_quantity <= 0 or result.avg_fill_price <= 0:
            logger.warning(
                "Invalid fill data, skipping position update",
                filled_quantity=result.filled_quantity,
                avg_fill_price=result.avg_fill_price,
            )
            return

        symbol = result.symbol
        fill_qty = result.filled_quantity
        fill_price = result.avg_fill_price

        # Get current position (0 if not exists)
        current_position = self._positions.get(symbol, 0.0)

        # Determine if this is a buy or sell
        if result.action == OrderAction.BUY:
            # BUY: increases position (or covers short)
            new_position = current_position + fill_qty
            realized_pnl = self._process_buy_fill(symbol, fill_qty, fill_price, current_position)
        else:  # SELL
            # SELL: decreases position (or opens short)
            new_position = current_position - fill_qty
            realized_pnl = self._process_sell_fill(symbol, fill_qty, fill_price, current_position)

        # Update position
        self._positions[symbol] = new_position

        # Clean up if position is zero
        if abs(new_position) < 1e-9:
            self._positions.pop(symbol, None)
            self._entry_prices.pop(symbol, None)

        # Update realized P&L
        if realized_pnl != 0.0:
            self._realized_pnl += realized_pnl
            self._state.current_daily_pnl += realized_pnl
            # Update daily P&L metric
            get_metrics().set_daily_pnl(self._state.current_daily_pnl)

        # Update position count
        self._state.open_position_count = len(self._positions)
        self._state.last_updated = datetime.now(timezone.utc).isoformat()

        logger.info(
            "Position updated on fill",
            symbol=symbol,
            action=result.action.value,
            filled=fill_qty,
            price=fill_price,
            previous_position=current_position,
            new_position=new_position,
            realized_pnl=realized_pnl,
            total_realized_pnl=self._realized_pnl,
            current_daily_pnl=self._state.current_daily_pnl,
        )

    def _process_buy_fill(
        self,
        symbol: str,
        fill_qty: float,
        fill_price: float,
        current_position: float,
    ) -> float:
        """
        Process a BUY fill for position tracking.

        If currently short, closes short position first (realizing P&L),
        then adds to long position if any quantity remains.

        Args:
            symbol: The trading symbol.
            fill_qty: Quantity filled.
            fill_price: Fill price.
            current_position: Current position before fill.

        Returns:
            Realized P&L from closing any short positions.
        """
        realized_pnl = 0.0

        if current_position < 0:
            # Currently short - buying covers the short
            qty_to_cover = min(fill_qty, abs(current_position))
            realized_pnl = self._close_position_fifo(symbol, qty_to_cover, fill_price, is_short=True)
            fill_qty -= qty_to_cover

        # Any remaining quantity opens/adds to long position
        if fill_qty > 0:
            if symbol not in self._entry_prices:
                self._entry_prices[symbol] = []
            self._entry_prices[symbol].append((fill_price, fill_qty))

        return realized_pnl

    def _process_sell_fill(
        self,
        symbol: str,
        fill_qty: float,
        fill_price: float,
        current_position: float,
    ) -> float:
        """
        Process a SELL fill for position tracking.

        If currently long, closes long position first (realizing P&L),
        then adds to short position if any quantity remains.

        Args:
            symbol: The trading symbol.
            fill_qty: Quantity filled.
            fill_price: Fill price.
            current_position: Current position before fill.

        Returns:
            Realized P&L from closing any long positions.
        """
        realized_pnl = 0.0

        if current_position > 0:
            # Currently long - selling closes the long
            qty_to_close = min(fill_qty, current_position)
            realized_pnl = self._close_position_fifo(symbol, qty_to_close, fill_price, is_short=False)
            fill_qty -= qty_to_close

        # Any remaining quantity opens/adds to short position
        if fill_qty > 0:
            if symbol not in self._entry_prices:
                self._entry_prices[symbol] = []
            self._entry_prices[symbol].append((fill_price, fill_qty))

        return realized_pnl

    def _close_position_fifo(
        self,
        symbol: str,
        qty_to_close: float,
        close_price: float,
        is_short: bool,
    ) -> float:
        """
        Close position using FIFO (First-In-First-Out) accounting.

        Args:
            symbol: The trading symbol.
            qty_to_close: Quantity to close.
            close_price: Price at which position is being closed.
            is_short: True if closing a short position, False for long.

        Returns:
            Realized P&L from closing the position.
        """
        if symbol not in self._entry_prices or not self._entry_prices[symbol]:
            # No entry prices tracked - can't calculate P&L
            logger.warning(
                "No entry prices found for position close",
                symbol=symbol,
                qty_to_close=qty_to_close,
            )
            return 0.0

        realized_pnl = 0.0
        remaining_to_close = qty_to_close
        entries = self._entry_prices[symbol]

        while remaining_to_close > 0 and entries:
            entry_price, entry_qty = entries[0]

            if entry_qty <= remaining_to_close:
                # Close entire entry lot
                if is_short:
                    # Short: profit when close price < entry price
                    realized_pnl += (entry_price - close_price) * entry_qty
                else:
                    # Long: profit when close price > entry price
                    realized_pnl += (close_price - entry_price) * entry_qty
                remaining_to_close -= entry_qty
                entries.pop(0)
            else:
                # Partial close of entry lot
                if is_short:
                    realized_pnl += (entry_price - close_price) * remaining_to_close
                else:
                    realized_pnl += (close_price - entry_price) * remaining_to_close
                entries[0] = (entry_price, entry_qty - remaining_to_close)
                remaining_to_close = 0

        return realized_pnl

    # =========================================================================
    # Position Query Methods
    # =========================================================================

    def get_position(self, symbol: str) -> float:
        """
        Get the current position for a symbol.

        Args:
            symbol: The trading symbol.

        Returns:
            Position quantity (positive=long, negative=short, 0=flat).
        """
        return self._positions.get(symbol, 0.0)

    def get_all_positions(self) -> dict[str, float]:
        """
        Get all current positions.

        Returns:
            Dictionary mapping symbols to quantities.
            Positive values indicate long positions, negative indicate short.
        """
        return self._positions.copy()

    def get_realized_pnl(self) -> float:
        """
        Get total realized P&L across all trades.

        Returns:
            Total realized P&L since initialization or last reset.
        """
        return self._realized_pnl

    def get_unrealized_pnl(self, current_prices: dict[str, float]) -> float:
        """
        Calculate mark-to-market unrealized P&L for all open positions.

        Uses the entry prices tracked via FIFO to calculate what the
        P&L would be if all positions were closed at current prices.

        Args:
            current_prices: Dictionary mapping symbols to current prices.

        Returns:
            Total unrealized P&L across all open positions.
            Missing prices for symbols will be skipped with a warning.
        """
        unrealized_pnl = 0.0

        for symbol, position in self._positions.items():
            if symbol not in current_prices:
                logger.warning(
                    "Missing price for unrealized P&L calculation",
                    symbol=symbol,
                    position=position,
                )
                continue

            current_price = current_prices[symbol]
            entries = self._entry_prices.get(symbol, [])

            if not entries:
                # No entry prices tracked - can't calculate unrealized P&L
                continue

            # Calculate unrealized P&L for this position
            for entry_price, entry_qty in entries:
                if position > 0:
                    # Long position: profit if current price > entry price
                    unrealized_pnl += (current_price - entry_price) * entry_qty
                else:
                    # Short position: profit if current price < entry price
                    unrealized_pnl += (entry_price - current_price) * entry_qty

        return unrealized_pnl

    async def close(self) -> None:
        """
        Close connections and cleanup resources.

        Should be called when the RiskManager is no longer needed.
        """
        # Save state before closing
        await self.save_state()

        # Close Redis connection if used
        if self._redis_client is not None:
            try:
                await self._redis_client.close()
                logger.debug("Redis connection closed")
            except Exception as e:
                logger.error(f"Error closing Redis connection: {e}")

        logger.info("RiskManager closed")

