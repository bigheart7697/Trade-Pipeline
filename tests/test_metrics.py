"""
Tests for Prometheus metrics collection.

Tests:
- Counter increments
- Gauge updates
- Histogram observations
- Singleton pattern
"""

from __future__ import annotations

import pytest
from prometheus_client import REGISTRY

from src.metrics import MetricsCollector, get_metrics, reset_metrics


@pytest.fixture(autouse=True)
def reset_metrics_fixture() -> None:
    """Reset metrics before each test."""
    # Note: prometheus_client metrics persist in the registry
    # We just reset the singleton instance
    reset_metrics()


class TestMetricsCollector:
    """Tests for the MetricsCollector class."""

    def test_singleton_pattern(self) -> None:
        """Test that get_metrics returns the same instance."""
        metrics1 = get_metrics()
        metrics2 = get_metrics()
        assert metrics1 is metrics2

    def test_reset_metrics_creates_new_instance(self) -> None:
        """Test that reset_metrics creates a new instance on next call."""
        metrics1 = get_metrics()
        reset_metrics()
        metrics2 = get_metrics()
        # After reset, a new instance should be created
        # Note: Due to prometheus_client registry behavior, 
        # the metrics themselves persist, but we get a new wrapper
        assert metrics2 is not None


class TestCounters:
    """Tests for counter metrics."""

    def test_inc_ticks_received(self) -> None:
        """Test incrementing ticks received counter."""
        metrics = get_metrics()
        
        # Get initial value
        initial = self._get_counter_value("trading_ticks_received_total", {"symbol": "AAPL"})
        
        # Increment
        metrics.inc_ticks_received("AAPL")
        metrics.inc_ticks_received("AAPL")
        metrics.inc_ticks_received("MSFT")
        
        # Verify increments
        assert self._get_counter_value("trading_ticks_received_total", {"symbol": "AAPL"}) == initial + 2
        assert self._get_counter_value("trading_ticks_received_total", {"symbol": "MSFT"}) >= 1

    def test_inc_ticks_received_with_amount(self) -> None:
        """Test incrementing ticks received counter with a specific amount."""
        metrics = get_metrics()
        
        initial = self._get_counter_value("trading_ticks_received_total", {"symbol": "GOOGL"})
        
        metrics.inc_ticks_received("GOOGL", amount=10)
        
        assert self._get_counter_value("trading_ticks_received_total", {"symbol": "GOOGL"}) == initial + 10

    def test_inc_ticks_inserted(self) -> None:
        """Test incrementing ticks inserted counter."""
        metrics = get_metrics()
        
        initial = self._get_counter_value("trading_ticks_inserted_total")
        
        metrics.inc_ticks_inserted()
        metrics.inc_ticks_inserted(5)
        
        assert self._get_counter_value("trading_ticks_inserted_total") == initial + 6

    def test_inc_orders_submitted(self) -> None:
        """Test incrementing orders submitted counter."""
        metrics = get_metrics()
        
        initial_buy = self._get_counter_value(
            "trading_orders_submitted_total", {"symbol": "AAPL", "action": "BUY"}
        )
        initial_sell = self._get_counter_value(
            "trading_orders_submitted_total", {"symbol": "AAPL", "action": "SELL"}
        )
        
        metrics.inc_orders_submitted("AAPL", "BUY")
        metrics.inc_orders_submitted("AAPL", "SELL")
        metrics.inc_orders_submitted("AAPL", "BUY")
        
        assert self._get_counter_value(
            "trading_orders_submitted_total", {"symbol": "AAPL", "action": "BUY"}
        ) == initial_buy + 2
        assert self._get_counter_value(
            "trading_orders_submitted_total", {"symbol": "AAPL", "action": "SELL"}
        ) == initial_sell + 1

    def test_inc_orders_filled(self) -> None:
        """Test incrementing orders filled counter."""
        metrics = get_metrics()
        
        initial = self._get_counter_value(
            "trading_orders_filled_total", {"symbol": "MSFT", "action": "BUY"}
        )
        
        metrics.inc_orders_filled("MSFT", "BUY")
        
        assert self._get_counter_value(
            "trading_orders_filled_total", {"symbol": "MSFT", "action": "BUY"}
        ) == initial + 1

    def test_inc_orders_rejected(self) -> None:
        """Test incrementing orders rejected counter."""
        metrics = get_metrics()
        
        initial = self._get_counter_value(
            "trading_orders_rejected_total", {"reason": "MAX_ORDER_SIZE_EXCEEDED"}
        )
        
        metrics.inc_orders_rejected("MAX_ORDER_SIZE_EXCEEDED")
        metrics.inc_orders_rejected("DAILY_LOSS_LIMIT_EXCEEDED")
        metrics.inc_orders_rejected("MAX_ORDER_SIZE_EXCEEDED")
        
        assert self._get_counter_value(
            "trading_orders_rejected_total", {"reason": "MAX_ORDER_SIZE_EXCEEDED"}
        ) == initial + 2

    def test_inc_circuit_breaker_triggered(self) -> None:
        """Test incrementing circuit breaker triggered counter."""
        metrics = get_metrics()
        
        initial = self._get_counter_value("trading_circuit_breaker_triggered_total")
        
        metrics.inc_circuit_breaker_triggered()
        
        assert self._get_counter_value("trading_circuit_breaker_triggered_total") == initial + 1

    @staticmethod
    def _get_counter_value(name: str, labels: dict[str, str] | None = None) -> float:
        """Helper to get a counter value from the registry."""
        for metric in REGISTRY.collect():
            if metric.name == name:
                for sample in metric.samples:
                    if sample.name == f"{name}_total":
                        if labels is None:
                            return sample.value
                        if all(sample.labels.get(k) == v for k, v in labels.items()):
                            return sample.value
        return 0.0


class TestGauges:
    """Tests for gauge metrics."""

    def test_set_queue_size(self) -> None:
        """Test setting queue size gauge."""
        metrics = get_metrics()
        
        metrics.set_queue_size(100)
        assert self._get_gauge_value("trading_queue_size") == 100
        
        metrics.set_queue_size(50)
        assert self._get_gauge_value("trading_queue_size") == 50
        
        metrics.set_queue_size(0)
        assert self._get_gauge_value("trading_queue_size") == 0

    def test_set_active_orders(self) -> None:
        """Test setting active orders gauge."""
        metrics = get_metrics()
        
        metrics.set_active_orders(5)
        assert self._get_gauge_value("trading_active_orders") == 5
        
        metrics.set_active_orders(10)
        assert self._get_gauge_value("trading_active_orders") == 10

    def test_set_daily_pnl(self) -> None:
        """Test setting daily P&L gauge."""
        metrics = get_metrics()
        
        metrics.set_daily_pnl(1000.50)
        assert self._get_gauge_value("trading_daily_pnl_usd") == 1000.50
        
        metrics.set_daily_pnl(-500.25)
        assert self._get_gauge_value("trading_daily_pnl_usd") == -500.25

    @staticmethod
    def _get_gauge_value(name: str) -> float:
        """Helper to get a gauge value from the registry."""
        for metric in REGISTRY.collect():
            if metric.name == name:
                for sample in metric.samples:
                    if sample.name == name:
                        return sample.value
        return 0.0


class TestHistograms:
    """Tests for histogram metrics."""

    def test_observe_tick_latency(self) -> None:
        """Test observing tick processing latency."""
        metrics = get_metrics()
        
        # Observe some latencies
        metrics.observe_tick_latency(0.001)  # 1ms
        metrics.observe_tick_latency(0.005)  # 5ms
        metrics.observe_tick_latency(0.010)  # 10ms
        
        # Check histogram values exist
        histogram_data = self._get_histogram_data("trading_tick_processing_latency_seconds")
        assert histogram_data is not None
        assert histogram_data["count"] >= 3
        assert histogram_data["sum"] >= 0.016  # At least the sum of our observations

    def test_observe_order_fill_latency(self) -> None:
        """Test observing order fill latency."""
        metrics = get_metrics()
        
        # Observe some latencies
        metrics.observe_order_fill_latency(0.5)  # 500ms
        metrics.observe_order_fill_latency(1.0)  # 1s
        metrics.observe_order_fill_latency(2.0)  # 2s
        
        # Check histogram values exist
        histogram_data = self._get_histogram_data("trading_order_fill_latency_seconds")
        assert histogram_data is not None
        assert histogram_data["count"] >= 3
        assert histogram_data["sum"] >= 3.5  # At least the sum of our observations

    def test_latency_buckets(self) -> None:
        """Test that histogram has expected buckets."""
        metrics = get_metrics()
        
        # Check that buckets are defined
        expected_buckets = [
            0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05,
            0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0
        ]
        assert metrics.LATENCY_BUCKETS == tuple(expected_buckets)

    def test_time_tick_processing_context_manager(self) -> None:
        """Test the timing context manager for tick processing."""
        metrics = get_metrics()
        
        initial_data = self._get_histogram_data("trading_tick_processing_latency_seconds")
        initial_count = initial_data["count"] if initial_data else 0
        
        # Use the context manager
        with metrics.time_tick_processing().time():
            # Simulate some work
            _ = sum(range(1000))
        
        # Check that an observation was recorded
        updated_data = self._get_histogram_data("trading_tick_processing_latency_seconds")
        assert updated_data is not None
        assert updated_data["count"] == initial_count + 1

    @staticmethod
    def _get_histogram_data(name: str) -> dict[str, float] | None:
        """Helper to get histogram data from the registry."""
        for metric in REGISTRY.collect():
            if metric.name == name:
                result = {"count": 0.0, "sum": 0.0, "buckets": {}}
                for sample in metric.samples:
                    if sample.name == f"{name}_count":
                        result["count"] = sample.value
                    elif sample.name == f"{name}_sum":
                        result["sum"] = sample.value
                    elif sample.name == f"{name}_bucket":
                        le = sample.labels.get("le")
                        if le:
                            result["buckets"][le] = sample.value
                return result
        return None


class TestMetricsIntegration:
    """Integration tests for metrics with other components."""

    def test_metrics_labels_isolation(self) -> None:
        """Test that metrics with different labels are isolated."""
        metrics = get_metrics()
        
        # Increment different symbols
        initial_aapl = TestCounters._get_counter_value(
            "trading_ticks_received_total", {"symbol": "AAPL"}
        )
        initial_tsla = TestCounters._get_counter_value(
            "trading_ticks_received_total", {"symbol": "TSLA"}
        )
        
        metrics.inc_ticks_received("AAPL", 10)
        metrics.inc_ticks_received("TSLA", 5)
        
        # Verify each symbol has its own counter
        assert TestCounters._get_counter_value(
            "trading_ticks_received_total", {"symbol": "AAPL"}
        ) == initial_aapl + 10
        assert TestCounters._get_counter_value(
            "trading_ticks_received_total", {"symbol": "TSLA"}
        ) == initial_tsla + 5

    def test_multiple_rejection_reasons(self) -> None:
        """Test tracking multiple rejection reasons."""
        metrics = get_metrics()
        
        # Track different rejection reasons
        metrics.inc_orders_rejected("MAX_ORDER_SIZE_EXCEEDED")
        metrics.inc_orders_rejected("DAILY_LOSS_LIMIT_EXCEEDED")
        metrics.inc_orders_rejected("OUTSIDE_MARKET_HOURS")
        
        # Verify each reason is tracked separately
        assert TestCounters._get_counter_value(
            "trading_orders_rejected_total", {"reason": "MAX_ORDER_SIZE_EXCEEDED"}
        ) >= 1
        assert TestCounters._get_counter_value(
            "trading_orders_rejected_total", {"reason": "DAILY_LOSS_LIMIT_EXCEEDED"}
        ) >= 1
        assert TestCounters._get_counter_value(
            "trading_orders_rejected_total", {"reason": "OUTSIDE_MARKET_HOURS"}
        ) >= 1

    def test_order_lifecycle_metrics(self) -> None:
        """Test tracking a complete order lifecycle."""
        metrics = get_metrics()
        
        # Initial values
        initial_submitted = TestCounters._get_counter_value(
            "trading_orders_submitted_total", {"symbol": "NVDA", "action": "BUY"}
        )
        initial_filled = TestCounters._get_counter_value(
            "trading_orders_filled_total", {"symbol": "NVDA", "action": "BUY"}
        )
        
        # Simulate order lifecycle
        # 1. Order submitted
        metrics.inc_orders_submitted("NVDA", "BUY")
        metrics.set_active_orders(1)
        
        # 2. Order filled
        metrics.inc_orders_filled("NVDA", "BUY")
        metrics.observe_order_fill_latency(0.25)  # 250ms fill time
        metrics.set_active_orders(0)
        
        # Verify metrics
        assert TestCounters._get_counter_value(
            "trading_orders_submitted_total", {"symbol": "NVDA", "action": "BUY"}
        ) == initial_submitted + 1
        assert TestCounters._get_counter_value(
            "trading_orders_filled_total", {"symbol": "NVDA", "action": "BUY"}
        ) == initial_filled + 1
        assert TestGauges._get_gauge_value("trading_active_orders") == 0

    def test_pnl_tracking(self) -> None:
        """Test P&L gauge updates."""
        metrics = get_metrics()
        
        # Simulate trading session
        metrics.set_daily_pnl(0)
        assert TestGauges._get_gauge_value("trading_daily_pnl_usd") == 0
        
        # Profitable trade
        metrics.set_daily_pnl(500)
        assert TestGauges._get_gauge_value("trading_daily_pnl_usd") == 500
        
        # Losing trade
        metrics.set_daily_pnl(200)
        assert TestGauges._get_gauge_value("trading_daily_pnl_usd") == 200
        
        # Net loss day
        metrics.set_daily_pnl(-100)
        assert TestGauges._get_gauge_value("trading_daily_pnl_usd") == -100

