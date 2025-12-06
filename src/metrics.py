"""
Prometheus metrics export for the trading pipeline.

Provides:
- MetricsCollector class with trading-specific metrics
- HTTP server for Prometheus scraping
- Singleton access pattern

Metrics include:
- Tick processing counters and latency histograms
- Order submission, fill, and rejection tracking
- Queue and position gauges
- Circuit breaker triggers
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from loguru import logger
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    start_http_server,
)

if TYPE_CHECKING:
    pass

# Module-level singleton instance
_metrics_instance: MetricsCollector | None = None
_metrics_lock = threading.Lock()


class MetricsCollector:
    """
    Centralized Prometheus metrics collector for the trading pipeline.

    Provides counters, gauges, and histograms for monitoring trading
    operations. Designed as a singleton to ensure consistent metric
    collection across all components.

    Metrics:
        Counters:
            - ticks_received_total: Total ticks received (by symbol)
            - ticks_inserted_total: Total ticks inserted to database
            - orders_submitted_total: Orders submitted (by symbol, action)
            - orders_filled_total: Orders filled (by symbol, action)
            - orders_rejected_total: Orders rejected (by reason)
            - circuit_breaker_triggered_total: Circuit breaker activations

        Gauges:
            - queue_size: Current tick queue size
            - active_orders: Current active orders count
            - daily_pnl: Current daily P&L in USD

        Histograms:
            - tick_processing_latency_seconds: Time to process ticks
            - order_fill_latency_seconds: Time from submission to fill

    Example:
        >>> metrics = get_metrics()
        >>> metrics.inc_ticks_received("AAPL")
        >>> metrics.observe_tick_latency(0.001)
    """

    # Histogram buckets for latency measurements
    LATENCY_BUCKETS = (
        0.0001,  # 0.1ms
        0.0005,  # 0.5ms
        0.001,   # 1ms
        0.005,   # 5ms
        0.01,    # 10ms
        0.025,   # 25ms
        0.05,    # 50ms
        0.1,     # 100ms
        0.25,    # 250ms
        0.5,     # 500ms
        1.0,     # 1s
        2.5,     # 2.5s
        5.0,     # 5s
        10.0,    # 10s
    )

    def __init__(self) -> None:
        """Initialize all Prometheus metrics."""
        # =====================================================================
        # Counters
        # =====================================================================
        self._ticks_received_total = Counter(
            "trading_ticks_received_total",
            "Total number of ticks received from market data feed",
            ["symbol"],
        )

        self._ticks_inserted_total = Counter(
            "trading_ticks_inserted_total",
            "Total number of ticks inserted into the database",
        )

        self._orders_submitted_total = Counter(
            "trading_orders_submitted_total",
            "Total number of orders submitted to the broker",
            ["symbol", "action"],
        )

        self._orders_filled_total = Counter(
            "trading_orders_filled_total",
            "Total number of orders that were filled",
            ["symbol", "action"],
        )

        self._orders_rejected_total = Counter(
            "trading_orders_rejected_total",
            "Total number of orders rejected by risk management",
            ["reason"],
        )

        self._circuit_breaker_triggered_total = Counter(
            "trading_circuit_breaker_triggered_total",
            "Total number of circuit breaker activations",
        )

        # =====================================================================
        # Gauges
        # =====================================================================
        self._queue_size = Gauge(
            "trading_queue_size",
            "Current size of the tick processing queue",
        )

        self._active_orders = Gauge(
            "trading_active_orders",
            "Current number of active (open) orders",
        )

        self._daily_pnl = Gauge(
            "trading_daily_pnl_usd",
            "Current daily realized P&L in USD",
        )

        # =====================================================================
        # Histograms
        # =====================================================================
        self._tick_processing_latency = Histogram(
            "trading_tick_processing_latency_seconds",
            "Time taken to process and queue a tick",
            buckets=self.LATENCY_BUCKETS,
        )

        self._order_fill_latency = Histogram(
            "trading_order_fill_latency_seconds",
            "Time from order submission to fill",
            buckets=self.LATENCY_BUCKETS,
        )

        logger.info("MetricsCollector initialized")

    # =========================================================================
    # Counter Methods
    # =========================================================================

    def inc_ticks_received(self, symbol: str, amount: int = 1) -> None:
        """
        Increment the ticks received counter for a symbol.

        Args:
            symbol: Trading symbol.
            amount: Number of ticks to add (default: 1).
        """
        self._ticks_received_total.labels(symbol=symbol).inc(amount)

    def inc_ticks_inserted(self, amount: int = 1) -> None:
        """
        Increment the ticks inserted counter.

        Args:
            amount: Number of ticks inserted (default: 1).
        """
        self._ticks_inserted_total.inc(amount)

    def inc_orders_submitted(self, symbol: str, action: str) -> None:
        """
        Increment the orders submitted counter.

        Args:
            symbol: Trading symbol.
            action: Order action ("BUY" or "SELL").
        """
        self._orders_submitted_total.labels(symbol=symbol, action=action).inc()

    def inc_orders_filled(self, symbol: str, action: str) -> None:
        """
        Increment the orders filled counter.

        Args:
            symbol: Trading symbol.
            action: Order action ("BUY" or "SELL").
        """
        self._orders_filled_total.labels(symbol=symbol, action=action).inc()

    def inc_orders_rejected(self, reason: str) -> None:
        """
        Increment the orders rejected counter.

        Args:
            reason: Rejection reason (e.g., "MAX_ORDER_SIZE_EXCEEDED").
        """
        self._orders_rejected_total.labels(reason=reason).inc()

    def inc_circuit_breaker_triggered(self) -> None:
        """Increment the circuit breaker triggered counter."""
        self._circuit_breaker_triggered_total.inc()

    # =========================================================================
    # Gauge Methods
    # =========================================================================

    def set_queue_size(self, size: int) -> None:
        """
        Set the current queue size.

        Args:
            size: Current number of items in the queue.
        """
        self._queue_size.set(size)

    def set_active_orders(self, count: int) -> None:
        """
        Set the current active orders count.

        Args:
            count: Current number of active orders.
        """
        self._active_orders.set(count)

    def set_daily_pnl(self, pnl: float) -> None:
        """
        Set the current daily P&L.

        Args:
            pnl: Current daily P&L in USD.
        """
        self._daily_pnl.set(pnl)

    # =========================================================================
    # Histogram Methods
    # =========================================================================

    def observe_tick_latency(self, latency_seconds: float) -> None:
        """
        Record a tick processing latency observation.

        Args:
            latency_seconds: Processing time in seconds.
        """
        self._tick_processing_latency.observe(latency_seconds)

    def observe_order_fill_latency(self, latency_seconds: float) -> None:
        """
        Record an order fill latency observation.

        Args:
            latency_seconds: Time from submission to fill in seconds.
        """
        self._order_fill_latency.observe(latency_seconds)

    # =========================================================================
    # Context Manager for Timing
    # =========================================================================

    def time_tick_processing(self) -> Histogram:
        """
        Get a context manager for timing tick processing.

        Returns:
            Histogram timer context manager.

        Example:
            >>> with metrics.time_tick_processing().time():
            ...     process_tick(tick)
        """
        return self._tick_processing_latency

    def time_order_fill(self) -> Histogram:
        """
        Get a context manager for timing order fills.

        Returns:
            Histogram timer context manager.

        Example:
            >>> with metrics.time_order_fill().time():
            ...     await submit_and_wait_for_fill(order)
        """
        return self._order_fill_latency


def get_metrics() -> MetricsCollector:
    """
    Get the singleton MetricsCollector instance.

    Thread-safe singleton accessor. Creates the instance on first call.

    Returns:
        The global MetricsCollector instance.

    Example:
        >>> metrics = get_metrics()
        >>> metrics.inc_ticks_received("AAPL")
    """
    global _metrics_instance

    if _metrics_instance is None:
        with _metrics_lock:
            # Double-check locking pattern
            if _metrics_instance is None:
                _metrics_instance = MetricsCollector()

    return _metrics_instance


def start_metrics_server(port: int = 9090, host: str = "0.0.0.0") -> None:
    """
    Start the Prometheus metrics HTTP server.

    Starts a background thread serving metrics at /metrics endpoint.
    Should be called once at application startup.

    Args:
        port: Port to serve metrics on (default: 9090).
        host: Host address to bind to (default: 0.0.0.0).

    Example:
        >>> start_metrics_server(port=9090)
        >>> # Metrics available at http://localhost:9090/metrics
    """
    logger.info(
        "Starting Prometheus metrics server",
        host=host,
        port=port,
        endpoint=f"http://{host}:{port}/metrics",
    )
    start_http_server(port, addr=host)
    logger.success(f"Prometheus metrics server started on port {port}")


def reset_metrics() -> None:
    """
    Reset the singleton metrics instance.

    Useful for testing to ensure a fresh metrics state.
    Note: This does not reset the Prometheus registry - metrics
    continue to accumulate. Use only in tests with proper isolation.
    """
    global _metrics_instance

    with _metrics_lock:
        _metrics_instance = None
        logger.debug("Metrics instance reset")

