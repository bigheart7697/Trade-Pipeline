"""
Strategy Engine with circuit breaker protection.

Provides:
- Market tick processing with circuit breaker monitoring
- Emergency stop coordination across risk manager and order executor
- Order blocking when circuit breaker is active
- Blocked order tracking for monitoring and audit

The StrategyEngine is the central coordinator that ensures trading
halts immediately during flash crash conditions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol

from loguru import logger

if TYPE_CHECKING:
    from src.risk.circuit_breaker import CircuitBreaker


class RiskManagerProtocol(Protocol):
    """Protocol for risk manager interface."""

    async def emergency_stop(self) -> bool:
        """Emergency stop - cancel all orders."""
        ...


class OrderExecutorProtocol(Protocol):
    """Protocol for order executor interface."""

    async def cancel_all_orders(self) -> int:
        """Cancel all pending orders."""
        ...


@dataclass
class Tick:
    """
    Represents a single market tick.

    Attributes:
        symbol: Trading symbol.
        price: Current price.
        size: Trade size.
        timestamp: Timestamp of the tick.
        exchange: Exchange identifier.
    """

    symbol: str
    price: float
    size: int
    timestamp: datetime
    exchange: str = "NYSE"


@dataclass
class BlockedOrder:
    """
    Record of an order that was blocked by the circuit breaker.

    Attributes:
        action: Order action (BUY/SELL).
        symbol: Trading symbol.
        quantity: Requested quantity.
        price: Requested price.
        timestamp: When the order was blocked.
        reason: Why it was blocked.
    """

    action: str
    symbol: str
    quantity: int
    price: float
    timestamp: datetime
    reason: str = "circuit_breaker_active"


class StrategyEngine:
    """
    Trading strategy engine with circuit breaker protection.

    The StrategyEngine coordinates market data processing with integrated
    flash crash protection. When the circuit breaker triggers, it:
    1. Calls emergency_stop() on the risk manager
    2. Calls cancel_all_orders() on the order executor
    3. Blocks all subsequent order attempts
    4. Tracks blocked orders for monitoring

    Example:
        >>> from src.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
        >>> 
        >>> config = CircuitBreakerConfig(price_drop_threshold_pct=5.0)
        >>> circuit_breaker = CircuitBreaker(config)
        >>> 
        >>> engine = StrategyEngine(
        ...     risk_manager=risk_mgr,
        ...     order_executor=executor,
        ...     circuit_breaker=circuit_breaker,
        ... )
        >>> 
        >>> # Process ticks
        >>> await engine.process_tick(tick)
        >>> 
        >>> # Check if trading is halted
        >>> if engine.circuit_breaker_active:
        ...     print("Trading halted - circuit breaker active")

    Attributes:
        circuit_breaker_active: Whether the circuit breaker is currently active.
        orders_attempted: List of all order attempts.
        buy_orders_blocked: List of blocked buy orders.
    """

    def __init__(
        self,
        risk_manager: RiskManagerProtocol,
        order_executor: OrderExecutorProtocol,
        circuit_breaker: "CircuitBreaker | None" = None,
        *,
        on_circuit_breaker_triggered: Callable[[], None] | None = None,
    ) -> None:
        """
        Initialize the strategy engine.

        Args:
            risk_manager: Risk manager for emergency stop.
            order_executor: Order executor for order cancellation.
            circuit_breaker: Optional circuit breaker instance. If not provided,
                creates a default one.
            on_circuit_breaker_triggered: Optional callback when circuit breaker fires.
        """
        self._risk_manager = risk_manager
        self._order_executor = order_executor
        self._on_circuit_breaker_triggered = on_circuit_breaker_triggered

        # Initialize circuit breaker if not provided
        if circuit_breaker is None:
            from src.risk.circuit_breaker import CircuitBreaker

            self._circuit_breaker = CircuitBreaker()
        else:
            self._circuit_breaker = circuit_breaker

        # Internal circuit breaker state tracking
        # This mirrors the circuit breaker state but allows the engine
        # to maintain its own triggered timestamp for response time tracking
        self._circuit_breaker_active = False
        self._circuit_breaker_triggered_at: datetime | None = None

        # Order tracking
        self._orders_attempted: list[dict[str, Any]] = []
        self._buy_orders_blocked: list[dict[str, Any]] = []

        logger.info(
            "StrategyEngine initialized",
            has_circuit_breaker=True,
            has_callback=on_circuit_breaker_triggered is not None,
        )

    @property
    def circuit_breaker_active(self) -> bool:
        """Check if circuit breaker is currently active."""
        return self._circuit_breaker_active

    @property
    def circuit_breaker_triggered_at(self) -> datetime | None:
        """Get timestamp when circuit breaker was triggered."""
        return self._circuit_breaker_triggered_at

    @property
    def orders_attempted(self) -> list[dict[str, Any]]:
        """Get list of all order attempts."""
        return self._orders_attempted.copy()

    @property
    def buy_orders_blocked(self) -> list[dict[str, Any]]:
        """Get list of blocked buy orders during crash."""
        return self._buy_orders_blocked.copy()

    @property
    def circuit_breaker(self) -> "CircuitBreaker":
        """Get the circuit breaker instance."""
        return self._circuit_breaker

    async def process_tick(self, tick: Tick) -> None:
        """
        Process an incoming market tick.

        Checks for flash crash conditions and triggers circuit breaker
        if price drop exceeds threshold.

        Args:
            tick: The incoming market tick.
        """
        # Check price with circuit breaker
        triggered = self._circuit_breaker.check_price(
            tick.symbol,
            tick.price,
            tick.timestamp,
        )

        # If circuit breaker was just triggered by this tick
        if triggered and not self._circuit_breaker_active:
            await self._trigger_circuit_breaker(
                tick.symbol,
                self._circuit_breaker.trigger_drop_pct or 0.0,
            )

    async def _trigger_circuit_breaker(self, symbol: str, drop_pct: float) -> None:
        """
        Trigger the circuit breaker - emergency stop all trading.

        This method is called when the circuit breaker detects a flash crash.
        It must complete within 500ms as per the requirements.

        Args:
            symbol: Symbol that triggered the breaker.
            drop_pct: The price drop percentage that triggered it.
        """
        self._circuit_breaker_active = True
        self._circuit_breaker_triggered_at = datetime.now(timezone.utc)

        # Log the critical alert (already logged by CircuitBreaker,
        # but we add engine-level logging)
        logger.critical(
            "StrategyEngine: Circuit breaker response initiated",
            symbol=symbol,
            drop_percentage=round(drop_pct, 2),
            timestamp=self._circuit_breaker_triggered_at.isoformat(),
        )

        # Execute callback if provided
        if self._on_circuit_breaker_triggered:
            self._on_circuit_breaker_triggered()

        # Cancel all orders via OrderExecutor
        try:
            cancelled_count = await self._order_executor.cancel_all_orders()
            logger.info(
                "Orders cancelled by circuit breaker",
                cancelled_count=cancelled_count,
            )
        except Exception as e:
            logger.error(
                "Error cancelling orders during circuit breaker trigger",
                error=str(e),
            )

        # Trigger emergency stop via RiskManager
        try:
            success = await self._risk_manager.emergency_stop()
            logger.info(
                "Emergency stop completed",
                success=success,
            )
        except Exception as e:
            logger.error(
                "Error during emergency stop",
                error=str(e),
            )

    def attempt_buy_order(
        self,
        symbol: str,
        quantity: int,
        price: float,
    ) -> bool:
        """
        Attempt to place a buy order.

        If circuit breaker is active, the order is blocked and logged.

        Args:
            symbol: Trading symbol.
            quantity: Order quantity.
            price: Order price.

        Returns:
            True if order was allowed, False if blocked.
        """
        order_info = {
            "action": "BUY",
            "symbol": symbol,
            "quantity": quantity,
            "price": price,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        self._orders_attempted.append(order_info)

        if self._circuit_breaker_active:
            self._buy_orders_blocked.append(order_info)
            logger.warning(
                "BUY ORDER BLOCKED - Circuit breaker active",
                symbol=symbol,
                quantity=quantity,
                price=price,
            )
            return False

        return True

    def attempt_sell_order(
        self,
        symbol: str,
        quantity: int,
        price: float,
    ) -> bool:
        """
        Attempt to place a sell order.

        If circuit breaker is active, the order is blocked and logged.

        Args:
            symbol: Trading symbol.
            quantity: Order quantity.
            price: Order price.

        Returns:
            True if order was allowed, False if blocked.
        """
        order_info = {
            "action": "SELL",
            "symbol": symbol,
            "quantity": quantity,
            "price": price,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        self._orders_attempted.append(order_info)

        if self._circuit_breaker_active:
            logger.warning(
                "SELL ORDER BLOCKED - Circuit breaker active",
                symbol=symbol,
                quantity=quantity,
                price=price,
            )
            return False

        return True

    def reset_circuit_breaker(self) -> bool:
        """
        Reset the circuit breaker (requires cooldown period to have elapsed).

        Returns:
            True if successfully reset, False if cooldown not elapsed.
        """
        success = self._circuit_breaker.reset()

        if success:
            self._circuit_breaker_active = False
            self._circuit_breaker_triggered_at = None
            logger.info("StrategyEngine: Circuit breaker reset successful")

        return success

    def force_reset_circuit_breaker(self) -> None:
        """
        Force reset the circuit breaker, bypassing cooldown.

        WARNING: Use with extreme caution.
        """
        self._circuit_breaker.force_reset()
        self._circuit_breaker_active = False
        self._circuit_breaker_triggered_at = None
        logger.warning("StrategyEngine: Circuit breaker force reset")

    def get_status(self) -> dict[str, Any]:
        """
        Get comprehensive engine status.

        Returns:
            Dictionary with current state information.
        """
        return {
            "circuit_breaker_active": self._circuit_breaker_active,
            "triggered_at": (
                self._circuit_breaker_triggered_at.isoformat()
                if self._circuit_breaker_triggered_at
                else None
            ),
            "orders_attempted_count": len(self._orders_attempted),
            "buy_orders_blocked_count": len(self._buy_orders_blocked),
            "circuit_breaker_status": self._circuit_breaker.get_status(),
        }

    def clear_order_history(self) -> None:
        """Clear order attempt and blocked order history."""
        self._orders_attempted.clear()
        self._buy_orders_blocked.clear()
        logger.debug("Order history cleared")

