"""
Test the mathematical calculations in BollingerReversionStrategy.

Scenario: Feed a fixed list of 20 prices and verify:
1. Mean is calculated correctly
2. SELL signal triggers when price is > 2 std devs above mean
3. No signal triggers for prices within the bands
"""

from datetime import datetime, timezone

import pytest

from src.interfaces import MarketTick, SignalDirection
from src.strategies.mean_reversion import BollingerReversionStrategy


def create_tick(symbol: str, price: float) -> MarketTick:
    """Helper to create a MarketTick with minimal required fields."""
    return MarketTick(
        symbol=symbol,
        price=price,
        size=100,
        timestamp=datetime.now(timezone.utc),
    )


class TestBollingerReversionMath:
    """Test mathematical calculations in the Bollinger Reversion strategy."""

    # Fixed list of 20 prices: [100.5, 101.5, 102.5, ..., 119.5]
    # Mean = 110.0, Sample Std Dev ≈ 5.916
    PRICES = [100.5 + i for i in range(20)]
    EXPECTED_MEAN = 110.0
    EXPECTED_STD = 5.916  # approximate, will use pytest.approx

    def test_mean_calculation(self) -> None:
        """Verify the strategy calculates mean == 110.0 for our fixed price list."""
        strategy = BollingerReversionStrategy(
            symbol="TEST",
            window=20,
            std_dev=2.0,
        )

        # Feed all 20 prices to warm up the strategy
        for price in self.PRICES:
            tick = create_tick("TEST", price)
            strategy.calculate_signals(tick)

        # After feeding 20 prices, strategy should be warmed up
        assert strategy.is_warmed_up, "Strategy should be warmed up after 20 prices"

        # Verify mean calculation
        assert strategy._last_mean == pytest.approx(
            self.EXPECTED_MEAN, abs=0.01
        ), f"Mean should be {self.EXPECTED_MEAN}"

        # Also verify std dev calculation
        assert strategy._last_std == pytest.approx(
            self.EXPECTED_STD, rel=0.01
        ), f"Std dev should be approximately {self.EXPECTED_STD}"

    def test_sell_signal_above_upper_band(self) -> None:
        """
        Verify SELL signal triggers when price is > 2 std devs above mean.

        With mean=110.0 and std≈5.916, upper_band ≈ 121.83.
        A price of 125 should trigger a SHORT (SELL) signal.
        """
        strategy = BollingerReversionStrategy(
            symbol="TEST",
            window=20,
            std_dev=2.0,
        )

        # Feed first 19 prices to nearly warm up
        for price in self.PRICES[:19]:
            tick = create_tick("TEST", price)
            strategy.calculate_signals(tick)

        assert not strategy.is_warmed_up, "Strategy should not be warmed up with only 19 prices"

        # Feed price 125 as the 20th price (extreme high price)
        extreme_price = 125.0
        tick = create_tick("TEST", extreme_price)
        signals = strategy.calculate_signals(tick)

        # Now strategy should be warmed up
        assert strategy.is_warmed_up, "Strategy should be warmed up after 20 prices"

        # Calculate expected upper band for verification
        # Window now contains: [100.5, 101.5, ..., 118.5, 125.0]
        # This shifts the mean slightly, but 125 should still be above upper band
        upper_band = strategy._last_mean + (2.0 * strategy._last_std)

        assert (
            extreme_price > upper_band
        ), f"Test price {extreme_price} should be above upper band {upper_band}"

        # Should have generated exactly one signal
        assert len(signals) == 1, f"Expected 1 signal, got {len(signals)}"

        # Signal should be SHORT (SELL)
        signal = signals[0]
        assert signal.direction == SignalDirection.SHORT, (
            f"Expected SHORT signal for price {extreme_price} above upper band, "
            f"got {signal.direction}"
        )
        assert signal.symbol == "TEST"

    def test_no_signal_within_bands(self) -> None:
        """
        Verify NO signal triggers when price is within bands.

        With mean=110.0 and std≈5.916:
        - upper_band ≈ 121.83
        - lower_band ≈ 98.17

        A price of 112 is within bands, so no signal should trigger.
        """
        strategy = BollingerReversionStrategy(
            symbol="TEST",
            window=20,
            std_dev=2.0,
        )

        # Feed first 19 prices to nearly warm up
        for price in self.PRICES[:19]:
            tick = create_tick("TEST", price)
            strategy.calculate_signals(tick)

        # Feed price 112 as the 20th price (within bands)
        moderate_price = 112.0
        tick = create_tick("TEST", moderate_price)
        signals = strategy.calculate_signals(tick)

        # Strategy should be warmed up
        assert strategy.is_warmed_up, "Strategy should be warmed up after 20 prices"

        # Calculate bands for verification
        upper_band = strategy._last_mean + (2.0 * strategy._last_std)
        lower_band = strategy._last_mean - (2.0 * strategy._last_std)

        assert lower_band < moderate_price < upper_band, (
            f"Test price {moderate_price} should be within bands "
            f"[{lower_band:.2f}, {upper_band:.2f}]"
        )

        # No signal should be generated
        assert len(signals) == 0, (
            f"Expected no signal for price {moderate_price} within bands, "
            f"but got {len(signals)} signal(s)"
        )


class TestBollingerReversionWithExactPrices:
    """
    Additional test using exact 20-price sequence for precise verification.

    Uses [100.5, 101.5, ..., 119.5] fed fully, then tests signal generation
    with subsequent prices.
    """

    def test_full_warmup_then_extreme_price(self) -> None:
        """
        Feed full 20 prices, verify stats, then feed extreme price.

        Note: When feeding the 21st price, the window slides (drops oldest).
        """
        strategy = BollingerReversionStrategy(
            symbol="TEST",
            window=20,
            std_dev=2.0,
        )

        prices = [100.5 + i for i in range(20)]

        # Feed all 20 prices
        for price in prices:
            tick = create_tick("TEST", price)
            strategy.calculate_signals(tick)

        # Verify exact mean and std after warmup
        assert strategy._last_mean == pytest.approx(110.0, abs=0.001)
        assert strategy._last_std == pytest.approx(5.916, rel=0.01)

        # Now feed an extreme high price (125)
        # Window will be [101.5, 102.5, ..., 119.5, 125.0]
        tick = create_tick("TEST", 125.0)
        signals = strategy.calculate_signals(tick)

        # Should trigger SHORT signal
        assert len(signals) == 1
        assert signals[0].direction == SignalDirection.SHORT

    def test_full_warmup_then_moderate_price(self) -> None:
        """
        Feed full 20 prices, then feed moderate price (112).

        Price 112 should be within bands and generate no signal.
        """
        strategy = BollingerReversionStrategy(
            symbol="TEST",
            window=20,
            std_dev=2.0,
        )

        prices = [100.5 + i for i in range(20)]

        # Feed all 20 prices
        for price in prices:
            tick = create_tick("TEST", price)
            strategy.calculate_signals(tick)

        # Feed moderate price (112) - should be within bands
        tick = create_tick("TEST", 112.0)
        signals = strategy.calculate_signals(tick)

        # No signal should be generated
        assert len(signals) == 0, "Price 112 should not trigger any signal"

    def test_buy_signal_below_lower_band(self) -> None:
        """
        Verify BUY signal triggers when price is < 2 std devs below mean.

        With mean≈110 and std≈5.916, lower_band ≈ 98.17.
        A price of 95 should trigger a LONG (BUY) signal.
        """
        strategy = BollingerReversionStrategy(
            symbol="TEST",
            window=20,
            std_dev=2.0,
        )

        prices = [100.5 + i for i in range(20)]

        # Feed all 20 prices
        for price in prices:
            tick = create_tick("TEST", price)
            strategy.calculate_signals(tick)

        # Feed extremely low price
        tick = create_tick("TEST", 95.0)
        signals = strategy.calculate_signals(tick)

        # Should trigger LONG signal
        assert len(signals) == 1
        assert signals[0].direction == SignalDirection.LONG

