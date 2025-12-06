"""
Tests for the RiskManager module.

Tests pre-trade validation, emergency stop, and state persistence.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.interfaces import (
    ExecutionResult,
    OrderAction,
    RejectedSignal,
    RejectionReason,
    SignalDirection,
    SignalEvent,
)
from src.risk import Portfolio, RiskManager, RiskSettings

if TYPE_CHECKING:
    pass


class TestRiskSettings:
    """Tests for RiskSettings configuration."""

    def test_default_settings(self) -> None:
        """Test default risk settings values."""
        settings = RiskSettings()
        assert settings.max_order_size_usd == 5000.0
        assert settings.max_daily_loss_pct == 2.0
        assert settings.market_open_time == "09:30"
        assert settings.market_close_time == "15:55"
        assert settings.kill_switch_timeout == 10.0
        assert settings.kill_switch_poll_interval == 1.0
        assert settings.use_redis is False

    def test_custom_settings(self) -> None:
        """Test custom risk settings."""
        settings = RiskSettings(
            max_order_size_usd=10000.0,
            max_daily_loss_pct=3.0,
            market_open_time="10:00",
            market_close_time="16:00",
        )
        assert settings.max_order_size_usd == 10000.0
        assert settings.max_daily_loss_pct == 3.0
        assert settings.market_open_time == "10:00"
        assert settings.market_close_time == "16:00"


class TestPortfolio:
    """Tests for Portfolio model."""

    def test_portfolio_creation(self) -> None:
        """Test creating a portfolio."""
        portfolio = Portfolio(
            account_equity=100000.0,
            open_position_count=5,
            unrealized_pnl=500.0,
            available_funds=50000.0,
        )
        assert portfolio.account_equity == 100000.0
        assert portfolio.open_position_count == 5
        assert portfolio.unrealized_pnl == 500.0
        assert portfolio.available_funds == 50000.0

    def test_portfolio_defaults(self) -> None:
        """Test portfolio default values."""
        portfolio = Portfolio(account_equity=100000.0)
        assert portfolio.open_position_count == 0
        assert portfolio.unrealized_pnl == 0.0
        assert portfolio.available_funds == 0.0


class TestRiskManagerCheckOrder:
    """Tests for RiskManager.check_order() method."""

    @pytest.fixture
    def mock_ib(self) -> MagicMock:
        """Create a mock IB instance."""
        return MagicMock()

    @pytest.fixture
    def mock_order(self) -> MagicMock:
        """Create a mock Order."""
        order = MagicMock()
        order.totalQuantity = 10
        return order

    @pytest.fixture
    def portfolio(self) -> Portfolio:
        """Create a test portfolio."""
        return Portfolio(account_equity=100000.0)

    @pytest.fixture
    def risk_manager(self, mock_ib: MagicMock) -> RiskManager:
        """Create a RiskManager with test settings."""
        settings = RiskSettings(
            max_order_size_usd=5000.0,
            max_daily_loss_pct=2.0,
            market_open_time="09:30",
            market_close_time="15:55",
        )
        return RiskManager(ib=mock_ib, settings=settings)

    def test_order_passes_all_checks(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order that passes all risk checks."""
        # Order value: 10 * 100 = $1000 (< $5000 limit)
        # Within market hours: 15:30 UTC = 10:30 AM ET (during EST)
        market_time = datetime(2024, 1, 15, 15, 30, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=market_time,
        )
        assert result is True

    def test_order_rejected_max_size(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order rejected due to exceeding max order size."""
        # Order value: 10 * 600 = $6000 (> $5000 limit)
        # 15:30 UTC = 10:30 AM ET (during EST)
        market_time = datetime(2024, 1, 15, 15, 30, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=600.0,
            current_portfolio=portfolio,
            timestamp=market_time,
        )
        assert result is False

    def test_order_rejected_at_max_size_boundary(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order at exactly $5001 is rejected."""
        mock_order.totalQuantity = 1
        # 15:30 UTC = 10:30 AM ET (during EST)
        market_time = datetime(2024, 1, 15, 15, 30, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=5001.0,
            current_portfolio=portfolio,
            timestamp=market_time,
        )
        assert result is False

    def test_order_rejected_daily_loss_limit(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order rejected due to daily loss limit exceeded."""
        # Set daily loss to > 2% of $100,000 = $2,000
        risk_manager.update_daily_pnl(-2500.0)
        # 15:30 UTC = 10:30 AM ET (during EST)
        market_time = datetime(2024, 1, 15, 15, 30, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=market_time,
        )
        assert result is False

    def test_order_accepted_within_daily_loss_limit(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order accepted when within daily loss limit."""
        # Set daily loss to < 2% of $100,000 = $2,000
        risk_manager.update_daily_pnl(-1500.0)
        # 15:30 UTC = 10:30 AM ET (during EST)
        market_time = datetime(2024, 1, 15, 15, 30, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=market_time,
        )
        assert result is True

    def test_order_rejected_before_market_open(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order rejected before market open (9:30 AM ET)."""
        # 14:00 UTC = 9:00 AM ET (during EST) - before market open
        pre_market_time = datetime(2024, 1, 15, 14, 0, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=pre_market_time,
        )
        assert result is False

    def test_order_rejected_after_market_close(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order rejected after market close cutoff (3:55 PM ET)."""
        # 21:00 UTC = 4:00 PM ET (during EST) - after market close
        after_hours_time = datetime(2024, 1, 15, 21, 0, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=after_hours_time,
        )
        assert result is False

    def test_order_accepted_at_market_open(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order accepted exactly at market open (9:30 AM ET)."""
        # 14:30 UTC = 9:30 AM ET (during EST) - exactly at market open
        market_open = datetime(2024, 1, 15, 14, 30, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=market_open,
        )
        assert result is True

    def test_order_accepted_at_market_close_cutoff(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order accepted exactly at market close cutoff (3:55 PM ET)."""
        # 20:55 UTC = 3:55 PM ET (during EST) - exactly at market close cutoff
        market_close = datetime(2024, 1, 15, 20, 55, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=market_close,
        )
        assert result is True


class TestRiskManagerEmergencyStop:
    """Tests for RiskManager.emergency_stop() method."""

    @pytest.fixture
    def mock_ib(self) -> MagicMock:
        """Create a mock IB instance."""
        ib = MagicMock()
        ib.reqGlobalCancel = MagicMock()
        ib.reqOpenOrders = MagicMock()
        ib.openTrades = MagicMock(return_value=[])
        return ib

    @pytest.fixture
    def risk_manager(self, mock_ib: MagicMock) -> RiskManager:
        """Create a RiskManager with fast poll settings for testing."""
        settings = RiskSettings(
            kill_switch_timeout=2.0,  # Short timeout for tests
            kill_switch_poll_interval=0.1,  # Fast polling for tests
        )
        return RiskManager(ib=mock_ib, settings=settings)

    async def test_emergency_stop_success(
        self,
        risk_manager: RiskManager,
        mock_ib: MagicMock,
    ) -> None:
        """Test emergency stop successfully cancels all orders."""
        result = await risk_manager.emergency_stop()

        mock_ib.reqGlobalCancel.assert_called_once()
        assert result is True

    async def test_emergency_stop_with_zombie_orders(
        self,
        mock_ib: MagicMock,
    ) -> None:
        """Test emergency stop with orders that won't cancel."""
        # Create a mock trade that persists
        mock_trade = MagicMock()
        mock_trade.order.orderId = 123
        mock_trade.contract.symbol = "AAPL"
        mock_trade.order.action = "BUY"
        mock_trade.order.totalQuantity = 100
        mock_trade.orderStatus.status = "Submitted"

        mock_ib.openTrades = MagicMock(return_value=[mock_trade])

        settings = RiskSettings(
            kill_switch_timeout=0.5,  # Very short timeout
            kill_switch_poll_interval=0.1,
        )
        risk_manager = RiskManager(ib=mock_ib, settings=settings)

        result = await risk_manager.emergency_stop()

        mock_ib.reqGlobalCancel.assert_called_once()
        assert result is False


class TestRiskManagerStatePersistence:
    """Tests for RiskManager state persistence."""

    @pytest.fixture
    def temp_state_file(self) -> Path:
        """Create a temporary file for state persistence."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            return Path(f.name)

    @pytest.fixture
    def mock_ib(self) -> MagicMock:
        """Create a mock IB instance."""
        return MagicMock()

    async def test_save_and_load_state_json(
        self,
        mock_ib: MagicMock,
        temp_state_file: Path,
    ) -> None:
        """Test saving and loading state from JSON file."""
        settings = RiskSettings(
            state_persistence_path=str(temp_state_file),
            use_redis=False,
        )
        risk_manager = RiskManager(ib=mock_ib, settings=settings)

        # Update state
        risk_manager.update_daily_pnl(-500.0)
        risk_manager.update_position_count(3)

        # Save state
        await risk_manager.save_state()

        # Create new instance and load state
        risk_manager2 = RiskManager(ib=mock_ib, settings=settings)
        await risk_manager2.load_state()

        assert risk_manager2.current_daily_pnl == -500.0
        assert risk_manager2.open_position_count == 3

        # Cleanup
        temp_state_file.unlink(missing_ok=True)

    async def test_load_state_no_file(
        self,
        mock_ib: MagicMock,
    ) -> None:
        """Test loading state when file doesn't exist."""
        settings = RiskSettings(
            state_persistence_path="/nonexistent/path/risk_state.json",
            use_redis=False,
        )
        risk_manager = RiskManager(ib=mock_ib, settings=settings)

        # Should not raise, just start fresh
        await risk_manager.load_state()
        assert risk_manager.current_daily_pnl == 0.0

    async def test_daily_reset_on_new_day(
        self,
        mock_ib: MagicMock,
        temp_state_file: Path,
    ) -> None:
        """Test that daily P&L resets on a new trading day."""
        settings = RiskSettings(
            state_persistence_path=str(temp_state_file),
            use_redis=False,
        )

        # Create state with yesterday's date
        yesterday_state = {
            "current_daily_pnl": -1000.0,
            "daily_pnl_date": "2020-01-01",  # Old date
            "open_position_count": 5,
            "last_updated": "2020-01-01T16:00:00+00:00",
        }
        with temp_state_file.open("w") as f:
            json.dump(yesterday_state, f)

        risk_manager = RiskManager(ib=mock_ib, settings=settings)
        await risk_manager.load_state()

        # P&L should be reset since it's a new day
        assert risk_manager.current_daily_pnl == 0.0

        # Cleanup
        temp_state_file.unlink(missing_ok=True)


class TestRiskManagerPortfolioTracking:
    """Tests for portfolio tracking and equity-based calculations."""

    @pytest.fixture
    def mock_ib(self) -> MagicMock:
        """Create a mock IB instance."""
        return MagicMock()

    @pytest.fixture
    def risk_manager(self, mock_ib: MagicMock) -> RiskManager:
        """Create a RiskManager with test settings."""
        settings = RiskSettings(
            max_order_size_usd=5000.0,
            max_daily_loss_pct=2.0,
            market_open_time="09:30",
            market_close_time="15:55",
        )
        return RiskManager(ib=mock_ib, settings=settings)

    @pytest.fixture
    def signal(self) -> SignalEvent:
        """Create a test signal."""
        return SignalEvent(
            symbol="AAPL",
            direction=SignalDirection.LONG,
            strength=0.5,
            strategy_id="test_strategy",
            timestamp=datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        )

    def test_portfolio_initially_none(self, risk_manager: RiskManager) -> None:
        """Test that portfolio is None on initialization."""
        assert risk_manager.portfolio is None

    def test_update_portfolio_tracked_correctly(
        self, risk_manager: RiskManager
    ) -> None:
        """Test that portfolio updates are tracked correctly."""
        portfolio = Portfolio(
            account_equity=50000.0,
            open_position_count=3,
            unrealized_pnl=500.0,
            available_funds=25000.0,
        )
        risk_manager.update_portfolio(portfolio)

        assert risk_manager.portfolio is not None
        assert risk_manager.portfolio.account_equity == 50000.0
        assert risk_manager.portfolio.open_position_count == 3
        assert risk_manager.portfolio.unrealized_pnl == 500.0
        assert risk_manager.portfolio.available_funds == 25000.0

    def test_update_portfolio_multiple_times(
        self, risk_manager: RiskManager
    ) -> None:
        """Test that portfolio can be updated multiple times."""
        portfolio1 = Portfolio(account_equity=50000.0)
        risk_manager.update_portfolio(portfolio1)
        assert risk_manager.portfolio.account_equity == 50000.0

        portfolio2 = Portfolio(account_equity=75000.0)
        risk_manager.update_portfolio(portfolio2)
        assert risk_manager.portfolio.account_equity == 75000.0

    def test_check_risk_daily_loss_with_actual_equity(
        self,
        risk_manager: RiskManager,
        signal: SignalEvent,
    ) -> None:
        """Test daily loss calculation uses actual portfolio equity."""
        # Set portfolio with $50,000 equity
        portfolio = Portfolio(account_equity=50000.0)
        risk_manager.update_portfolio(portfolio)

        # Set daily loss to > 2% of $50,000 = $1,000
        risk_manager.update_daily_pnl(-1500.0)

        # Mock datetime to be within market hours
        with patch("src.risk.risk_manager.datetime") as mock_datetime:
            mock_datetime.now.return_value = datetime(
                2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc
            )
            mock_datetime.side_effect = lambda *args, **kwargs: datetime(
                *args, **kwargs
            )

            result = risk_manager.check_risk(signal, current_price=100.0)

        assert isinstance(result, RejectedSignal)
        assert result.reason == RejectionReason.DAILY_LOSS_LIMIT_EXCEEDED

    def test_check_risk_daily_loss_accepted_with_larger_equity(
        self,
        risk_manager: RiskManager,
        signal: SignalEvent,
    ) -> None:
        """Test same loss is accepted with larger account equity."""
        # Set portfolio with $200,000 equity
        portfolio = Portfolio(account_equity=200000.0)
        risk_manager.update_portfolio(portfolio)

        # Set daily loss to $1,500 = 0.75% of $200,000 (within 2% limit)
        risk_manager.update_daily_pnl(-1500.0)

        # Mock datetime to be within market hours
        with patch("src.risk.risk_manager.datetime") as mock_datetime:
            mock_datetime.now.return_value = datetime(
                2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc
            )
            mock_datetime.side_effect = lambda *args, **kwargs: datetime(
                *args, **kwargs
            )

            result = risk_manager.check_risk(signal, current_price=100.0)

        # Should pass - daily loss is within limit for larger equity
        assert not isinstance(result, RejectedSignal)

    def test_check_risk_portfolio_none_skips_daily_loss_check(
        self,
        risk_manager: RiskManager,
        signal: SignalEvent,
    ) -> None:
        """Test that daily loss check is skipped when portfolio is None."""
        # Don't set portfolio (remains None)
        assert risk_manager.portfolio is None

        # Set a daily loss that would fail with small equity
        risk_manager.update_daily_pnl(-5000.0)

        # Mock datetime to be within market hours
        with patch("src.risk.risk_manager.datetime") as mock_datetime:
            mock_datetime.now.return_value = datetime(
                2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc
            )
            mock_datetime.side_effect = lambda *args, **kwargs: datetime(
                *args, **kwargs
            )

            result = risk_manager.check_risk(signal, current_price=100.0)

        # Should pass because daily loss check is skipped when portfolio is None
        assert not isinstance(result, RejectedSignal)

    def test_check_risk_with_zero_equity_skips_daily_loss_check(
        self,
        risk_manager: RiskManager,
        signal: SignalEvent,
    ) -> None:
        """Test that daily loss check is skipped when equity is zero."""
        # Set portfolio with 0 equity
        portfolio = Portfolio(account_equity=0.0)
        risk_manager.update_portfolio(portfolio)

        # Set a daily loss
        risk_manager.update_daily_pnl(-1000.0)

        # Mock datetime to be within market hours
        with patch("src.risk.risk_manager.datetime") as mock_datetime:
            mock_datetime.now.return_value = datetime(
                2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc
            )
            mock_datetime.side_effect = lambda *args, **kwargs: datetime(
                *args, **kwargs
            )

            result = risk_manager.check_risk(signal, current_price=100.0)

        # Should pass because daily loss check is skipped when equity is 0
        assert not isinstance(result, RejectedSignal)

    def test_check_order_uses_passed_portfolio_equity(
        self,
        risk_manager: RiskManager,
    ) -> None:
        """Test check_order uses the passed portfolio's equity consistently."""
        order = MagicMock()
        order.totalQuantity = 10
        # 15:30 UTC = 10:30 AM ET (during EST)
        market_time = datetime(2024, 1, 15, 15, 30, 0, tzinfo=timezone.utc)

        # Set daily loss that would exceed 2% of $25,000 but not $100,000
        risk_manager.update_daily_pnl(-600.0)  # 2.4% of $25k, 0.6% of $100k

        # With small portfolio ($25,000), should be rejected
        small_portfolio = Portfolio(account_equity=25000.0)
        result = risk_manager.check_order(
            order=order,
            price=100.0,
            current_portfolio=small_portfolio,
            timestamp=market_time,
        )
        assert result is False

        # With larger portfolio ($100,000), should be accepted
        large_portfolio = Portfolio(account_equity=100000.0)
        result = risk_manager.check_order(
            order=order,
            price=100.0,
            current_portfolio=large_portfolio,
            timestamp=market_time,
        )
        assert result is True


class TestRiskManagerTimezoneMarketHours:
    """Tests for timezone-aware market hours checking."""

    @pytest.fixture
    def mock_ib(self) -> MagicMock:
        """Create a mock IB instance."""
        return MagicMock()

    @pytest.fixture
    def mock_order(self) -> MagicMock:
        """Create a mock Order."""
        order = MagicMock()
        order.totalQuantity = 10
        return order

    @pytest.fixture
    def portfolio(self) -> Portfolio:
        """Create a test portfolio."""
        return Portfolio(account_equity=100000.0)

    @pytest.fixture
    def risk_manager(self, mock_ib: MagicMock) -> RiskManager:
        """Create a RiskManager with test settings."""
        settings = RiskSettings(
            max_order_size_usd=5000.0,
            max_daily_loss_pct=2.0,
            market_open_time="09:30",
            market_close_time="15:55",
        )
        return RiskManager(ib=mock_ib, settings=settings)

    def test_order_rejected_14_00_utc_before_market_open(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order at 14:00 UTC is rejected (9:00 AM ET during EST - before 9:30 open)."""
        # January is EST (UTC-5), so 14:00 UTC = 09:00 ET
        utc_time = datetime(2024, 1, 15, 14, 0, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=utc_time,
        )
        assert result is False, "Order at 14:00 UTC (9:00 AM ET) should be rejected (before market open)"

    def test_order_accepted_14_30_utc_at_market_open(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order at 14:30 UTC is accepted (9:30 AM ET during EST - market open)."""
        # January is EST (UTC-5), so 14:30 UTC = 09:30 ET
        utc_time = datetime(2024, 1, 15, 14, 30, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=utc_time,
        )
        assert result is True, "Order at 14:30 UTC (9:30 AM ET) should be accepted (market open)"

    def test_order_accepted_19_55_utc_before_market_close(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order at 19:55 UTC is accepted (2:55 PM ET during EST - before 3:55 close)."""
        # January is EST (UTC-5), so 19:55 UTC = 14:55 ET
        utc_time = datetime(2024, 1, 15, 19, 55, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=utc_time,
        )
        assert result is True, "Order at 19:55 UTC (2:55 PM ET) should be accepted"

    def test_order_rejected_21_00_utc_after_market_close(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order at 21:00 UTC is rejected (4:00 PM ET during EST - after 3:55 close)."""
        # January is EST (UTC-5), so 21:00 UTC = 16:00 ET
        utc_time = datetime(2024, 1, 15, 21, 0, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=utc_time,
        )
        assert result is False, "Order at 21:00 UTC (4:00 PM ET) should be rejected (after market close)"

    def test_order_at_20_00_utc_during_est_rejected(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order at 20:00 UTC during EST (3:00 PM ET) is accepted."""
        # January is EST (UTC-5), so 20:00 UTC = 15:00 ET (within market hours)
        utc_time = datetime(2024, 1, 15, 20, 0, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=utc_time,
        )
        assert result is True, "Order at 20:00 UTC (3:00 PM ET during EST) should be accepted"

    def test_order_at_20_00_utc_during_edt_rejected(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test order at 20:00 UTC during EDT (4:00 PM ET) is rejected."""
        # July is EDT (UTC-4), so 20:00 UTC = 16:00 ET (after market hours)
        utc_time = datetime(2024, 7, 15, 20, 0, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=utc_time,
        )
        assert result is False, "Order at 20:00 UTC (4:00 PM ET during EDT) should be rejected"

    def test_dst_transition_day_spring_forward(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test market hours work correctly on DST spring forward day (second Sunday of March)."""
        # On March 10, 2024 (DST starts), clocks spring forward at 2:00 AM local time
        # After the transition, we're in EDT (UTC-4)
        # 14:30 UTC should be 10:30 AM ET (EDT)
        utc_time = datetime(2024, 3, 10, 14, 30, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=utc_time,
        )
        assert result is True, "Order after DST spring forward should work correctly"

    def test_dst_transition_day_fall_back(
        self,
        risk_manager: RiskManager,
        mock_order: MagicMock,
        portfolio: Portfolio,
    ) -> None:
        """Test market hours work correctly on DST fall back day (first Sunday of November)."""
        # On November 3, 2024 (DST ends), clocks fall back at 2:00 AM local time
        # After the transition, we're in EST (UTC-5)
        # 14:30 UTC should be 9:30 AM ET (EST)
        utc_time = datetime(2024, 11, 3, 14, 30, 0, tzinfo=timezone.utc)

        result = risk_manager.check_order(
            order=mock_order,
            price=100.0,
            current_portfolio=portfolio,
            timestamp=utc_time,
        )
        assert result is True, "Order after DST fall back should work correctly"

    def test_check_risk_timezone_awareness(
        self,
        risk_manager: RiskManager,
    ) -> None:
        """Test check_risk also handles timezones correctly."""
        signal = SignalEvent(
            symbol="AAPL",
            direction=SignalDirection.LONG,
            strength=0.5,
            strategy_id="test_strategy",
            timestamp=datetime.now(timezone.utc),
        )

        # Mock datetime.now to return 14:00 UTC in January (9:00 AM ET - before open)
        with patch("src.risk.risk_manager.datetime") as mock_datetime:
            mock_datetime.now.return_value = datetime(
                2024, 1, 15, 14, 0, 0, tzinfo=timezone.utc
            )
            mock_datetime.side_effect = lambda *args, **kwargs: datetime(*args, **kwargs)

            result = risk_manager.check_risk(signal, current_price=100.0)

        assert isinstance(result, RejectedSignal)
        assert result.reason == RejectionReason.OUTSIDE_MARKET_HOURS

    def test_check_risk_accepts_during_market_hours_utc(
        self,
        risk_manager: RiskManager,
    ) -> None:
        """Test check_risk accepts orders during market hours with UTC conversion."""
        signal = SignalEvent(
            symbol="AAPL",
            direction=SignalDirection.LONG,
            strength=0.5,
            strategy_id="test_strategy",
            timestamp=datetime.now(timezone.utc),
        )

        # Mock datetime.now to return 14:30 UTC in January (9:30 AM ET - market open)
        with patch("src.risk.risk_manager.datetime") as mock_datetime:
            mock_datetime.now.return_value = datetime(
                2024, 1, 15, 14, 30, 0, tzinfo=timezone.utc
            )
            mock_datetime.side_effect = lambda *args, **kwargs: datetime(*args, **kwargs)

            result = risk_manager.check_risk(signal, current_price=100.0)

        # Should not be rejected for market hours
        assert not isinstance(result, RejectedSignal) or result.reason != RejectionReason.OUTSIDE_MARKET_HOURS


class TestRiskManagerIntegration:
    """Integration tests for RiskManager."""

    @pytest.fixture
    def mock_ib(self) -> MagicMock:
        """Create a mock IB instance."""
        ib = MagicMock()
        ib.reqGlobalCancel = MagicMock()
        ib.reqOpenOrders = MagicMock()
        ib.openTrades = MagicMock(return_value=[])
        return ib

    async def test_full_workflow(
        self,
        mock_ib: MagicMock,
    ) -> None:
        """Test full risk management workflow."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_file = Path(f.name)

        try:
            settings = RiskSettings(
                max_order_size_usd=5000.0,
                max_daily_loss_pct=2.0,
                state_persistence_path=str(temp_file),
                kill_switch_timeout=1.0,
                kill_switch_poll_interval=0.1,
            )
            risk_manager = RiskManager(ib=mock_ib, settings=settings)

            # Load initial state
            await risk_manager.load_state()
            assert risk_manager.current_daily_pnl == 0.0

            # Simulate some trades
            risk_manager.update_daily_pnl(200.0)  # Profit
            risk_manager.update_daily_pnl(-500.0)  # Loss
            assert risk_manager.current_daily_pnl == -300.0

            # Save state
            await risk_manager.save_state()

            # Check order validation
            order = MagicMock()
            order.totalQuantity = 10
            portfolio = Portfolio(account_equity=100000.0)
            # 15:30 UTC = 10:30 AM ET (during EST)
            market_time = datetime(2024, 1, 15, 15, 30, 0, tzinfo=timezone.utc)

            # Order should pass (within limits)
            assert risk_manager.check_order(
                order=order,
                price=100.0,
                current_portfolio=portfolio,
                timestamp=market_time,
            )

            # Emergency stop
            result = await risk_manager.emergency_stop()
            assert result is True

            # Close
            await risk_manager.close()

        finally:
            temp_file.unlink(missing_ok=True)


class TestPositionTracking:
    """Tests for position tracking on fills."""

    @pytest.fixture
    def mock_ib(self) -> MagicMock:
        """Create a mock IB instance."""
        return MagicMock()

    @pytest.fixture
    def risk_manager(self, mock_ib: MagicMock) -> RiskManager:
        """Create a RiskManager with test settings."""
        settings = RiskSettings(
            max_order_size_usd=50000.0,
            max_daily_loss_pct=5.0,
        )
        return RiskManager(ib=mock_ib, settings=settings)

    def test_buy_opens_long_position(self, risk_manager: RiskManager) -> None:
        """Test that a BUY fill opens a long position."""
        result = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )

        risk_manager.update_on_fill(result)

        assert risk_manager.get_position("AAPL") == 100.0
        assert "AAPL" in risk_manager.get_all_positions()
        assert risk_manager.get_realized_pnl() == 0.0  # No P&L on open

    def test_sell_opens_short_position(self, risk_manager: RiskManager) -> None:
        """Test that a SELL fill without existing position opens a short."""
        result = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )

        risk_manager.update_on_fill(result)

        assert risk_manager.get_position("AAPL") == -100.0
        assert risk_manager.get_realized_pnl() == 0.0  # No P&L on open

    def test_multiple_buys_aggregate_position(self, risk_manager: RiskManager) -> None:
        """Test that multiple BUY fills aggregate correctly."""
        # First buy
        result1 = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=50,
            filled_quantity=50.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(result1)

        # Second buy
        result2 = ExecutionResult(
            success=True,
            order_id=2,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=75,
            filled_quantity=75.0,
            avg_fill_price=155.0,
        )
        risk_manager.update_on_fill(result2)

        assert risk_manager.get_position("AAPL") == 125.0
        assert risk_manager.get_realized_pnl() == 0.0

    def test_sell_closes_long_with_profit(self, risk_manager: RiskManager) -> None:
        """Test selling a long position realizes profit correctly."""
        # Open long at $150
        buy_result = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(buy_result)

        # Close long at $160 (profit of $10 * 100 = $1000)
        sell_result = ExecutionResult(
            success=True,
            order_id=2,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=160.0,
        )
        risk_manager.update_on_fill(sell_result)

        assert risk_manager.get_position("AAPL") == 0.0
        assert risk_manager.get_realized_pnl() == 1000.0
        assert risk_manager.current_daily_pnl == 1000.0

    def test_sell_closes_long_with_loss(self, risk_manager: RiskManager) -> None:
        """Test selling a long position realizes loss correctly."""
        # Open long at $150
        buy_result = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(buy_result)

        # Close long at $140 (loss of $10 * 100 = -$1000)
        sell_result = ExecutionResult(
            success=True,
            order_id=2,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=140.0,
        )
        risk_manager.update_on_fill(sell_result)

        assert risk_manager.get_position("AAPL") == 0.0
        assert risk_manager.get_realized_pnl() == -1000.0
        assert risk_manager.current_daily_pnl == -1000.0

    def test_buy_covers_short_with_profit(self, risk_manager: RiskManager) -> None:
        """Test buying to cover short realizes profit correctly."""
        # Open short at $150
        sell_result = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(sell_result)

        # Cover short at $140 (profit of $10 * 100 = $1000)
        buy_result = ExecutionResult(
            success=True,
            order_id=2,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=140.0,
        )
        risk_manager.update_on_fill(buy_result)

        assert risk_manager.get_position("AAPL") == 0.0
        assert risk_manager.get_realized_pnl() == 1000.0

    def test_partial_close_calculates_pnl_correctly(self, risk_manager: RiskManager) -> None:
        """Test partial position close calculates P&L correctly."""
        # Open long at $150 for 100 shares
        buy_result = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(buy_result)

        # Sell 50 shares at $160 (profit of $10 * 50 = $500)
        sell_result = ExecutionResult(
            success=True,
            order_id=2,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=50,
            filled_quantity=50.0,
            avg_fill_price=160.0,
        )
        risk_manager.update_on_fill(sell_result)

        assert risk_manager.get_position("AAPL") == 50.0
        assert risk_manager.get_realized_pnl() == 500.0

    def test_position_count_updates_correctly(self, risk_manager: RiskManager) -> None:
        """Test that open position count updates on fills."""
        assert risk_manager.open_position_count == 0

        # Open AAPL position
        result1 = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(result1)
        assert risk_manager.open_position_count == 1

        # Open MSFT position
        result2 = ExecutionResult(
            success=True,
            order_id=2,
            symbol="MSFT",
            action=OrderAction.BUY,
            quantity=50,
            filled_quantity=50.0,
            avg_fill_price=400.0,
        )
        risk_manager.update_on_fill(result2)
        assert risk_manager.open_position_count == 2

        # Close AAPL position
        result3 = ExecutionResult(
            success=True,
            order_id=3,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=155.0,
        )
        risk_manager.update_on_fill(result3)
        assert risk_manager.open_position_count == 1

    def test_failed_fill_ignored(self, risk_manager: RiskManager) -> None:
        """Test that failed fills don't update positions."""
        result = ExecutionResult(
            success=False,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            error_message="Connection error",
        )
        risk_manager.update_on_fill(result)

        assert risk_manager.get_position("AAPL") == 0.0
        assert risk_manager.get_all_positions() == {}

    def test_invalid_fill_data_ignored(self, risk_manager: RiskManager) -> None:
        """Test that fills with invalid data are ignored."""
        # Zero quantity
        result = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=0.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(result)
        assert risk_manager.get_position("AAPL") == 0.0


class TestFIFOAccounting:
    """Tests for FIFO (First-In-First-Out) P&L calculation."""

    @pytest.fixture
    def mock_ib(self) -> MagicMock:
        """Create a mock IB instance."""
        return MagicMock()

    @pytest.fixture
    def risk_manager(self, mock_ib: MagicMock) -> RiskManager:
        """Create a RiskManager with test settings."""
        settings = RiskSettings(max_order_size_usd=100000.0)
        return RiskManager(ib=mock_ib, settings=settings)

    def test_fifo_multiple_lots_profit(self, risk_manager: RiskManager) -> None:
        """Test FIFO accounting with multiple entry lots - profitable close."""
        # Buy 50 shares at $100
        buy1 = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=50,
            filled_quantity=50.0,
            avg_fill_price=100.0,
        )
        risk_manager.update_on_fill(buy1)

        # Buy 50 shares at $110
        buy2 = ExecutionResult(
            success=True,
            order_id=2,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=50,
            filled_quantity=50.0,
            avg_fill_price=110.0,
        )
        risk_manager.update_on_fill(buy2)

        # Sell 75 shares at $120
        # FIFO: First closes 50 @ $100 (profit $1000), then 25 @ $110 (profit $250)
        # Total profit: $1250
        sell = ExecutionResult(
            success=True,
            order_id=3,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=75,
            filled_quantity=75.0,
            avg_fill_price=120.0,
        )
        risk_manager.update_on_fill(sell)

        assert risk_manager.get_position("AAPL") == 25.0
        assert risk_manager.get_realized_pnl() == 1250.0

    def test_fifo_multiple_lots_loss(self, risk_manager: RiskManager) -> None:
        """Test FIFO accounting with multiple entry lots - losing close."""
        # Buy 100 shares at $150
        buy1 = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(buy1)

        # Buy 100 shares at $160
        buy2 = ExecutionResult(
            success=True,
            order_id=2,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=160.0,
        )
        risk_manager.update_on_fill(buy2)

        # Sell all 200 shares at $140
        # FIFO: 100 @ $150 (loss $1000), 100 @ $160 (loss $2000)
        # Total loss: -$3000
        sell = ExecutionResult(
            success=True,
            order_id=3,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=200,
            filled_quantity=200.0,
            avg_fill_price=140.0,
        )
        risk_manager.update_on_fill(sell)

        assert risk_manager.get_position("AAPL") == 0.0
        assert risk_manager.get_realized_pnl() == -3000.0

    def test_fifo_short_position(self, risk_manager: RiskManager) -> None:
        """Test FIFO accounting for short positions."""
        # Short 50 shares at $100
        sell1 = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=50,
            filled_quantity=50.0,
            avg_fill_price=100.0,
        )
        risk_manager.update_on_fill(sell1)

        # Short 50 more shares at $110
        sell2 = ExecutionResult(
            success=True,
            order_id=2,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=50,
            filled_quantity=50.0,
            avg_fill_price=110.0,
        )
        risk_manager.update_on_fill(sell2)

        # Cover 75 shares at $90
        # FIFO: 50 shorted @ $100, cover @ $90 (profit $500)
        #       25 shorted @ $110, cover @ $90 (profit $500)
        # Total profit: $1000
        buy = ExecutionResult(
            success=True,
            order_id=3,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=75,
            filled_quantity=75.0,
            avg_fill_price=90.0,
        )
        risk_manager.update_on_fill(buy)

        assert risk_manager.get_position("AAPL") == -25.0
        assert risk_manager.get_realized_pnl() == 1000.0


class TestUnrealizedPnL:
    """Tests for unrealized P&L calculation."""

    @pytest.fixture
    def mock_ib(self) -> MagicMock:
        """Create a mock IB instance."""
        return MagicMock()

    @pytest.fixture
    def risk_manager(self, mock_ib: MagicMock) -> RiskManager:
        """Create a RiskManager with test settings."""
        settings = RiskSettings(max_order_size_usd=100000.0)
        return RiskManager(ib=mock_ib, settings=settings)

    def test_unrealized_pnl_long_position_profit(self, risk_manager: RiskManager) -> None:
        """Test unrealized P&L for profitable long position."""
        # Buy 100 shares at $150
        buy = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(buy)

        # Current price is $160
        unrealized = risk_manager.get_unrealized_pnl({"AAPL": 160.0})
        assert unrealized == 1000.0  # ($160 - $150) * 100

    def test_unrealized_pnl_long_position_loss(self, risk_manager: RiskManager) -> None:
        """Test unrealized P&L for losing long position."""
        # Buy 100 shares at $150
        buy = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(buy)

        # Current price is $140
        unrealized = risk_manager.get_unrealized_pnl({"AAPL": 140.0})
        assert unrealized == -1000.0  # ($140 - $150) * 100

    def test_unrealized_pnl_short_position_profit(self, risk_manager: RiskManager) -> None:
        """Test unrealized P&L for profitable short position."""
        # Short 100 shares at $150
        sell = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(sell)

        # Current price is $140 (profit for short)
        unrealized = risk_manager.get_unrealized_pnl({"AAPL": 140.0})
        assert unrealized == 1000.0  # ($150 - $140) * 100

    def test_unrealized_pnl_multiple_positions(self, risk_manager: RiskManager) -> None:
        """Test unrealized P&L across multiple positions."""
        # Buy AAPL
        buy_aapl = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(buy_aapl)

        # Buy MSFT
        buy_msft = ExecutionResult(
            success=True,
            order_id=2,
            symbol="MSFT",
            action=OrderAction.BUY,
            quantity=50,
            filled_quantity=50.0,
            avg_fill_price=400.0,
        )
        risk_manager.update_on_fill(buy_msft)

        # AAPL up $10, MSFT down $20
        unrealized = risk_manager.get_unrealized_pnl({"AAPL": 160.0, "MSFT": 380.0})
        # AAPL: ($160 - $150) * 100 = $1000
        # MSFT: ($380 - $400) * 50 = -$1000
        assert unrealized == 0.0

    def test_unrealized_pnl_missing_price(self, risk_manager: RiskManager) -> None:
        """Test unrealized P&L skips positions without prices."""
        # Buy AAPL
        buy = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(buy)

        # No price provided for AAPL
        unrealized = risk_manager.get_unrealized_pnl({})
        assert unrealized == 0.0

    def test_unrealized_pnl_no_positions(self, risk_manager: RiskManager) -> None:
        """Test unrealized P&L with no positions."""
        unrealized = risk_manager.get_unrealized_pnl({"AAPL": 150.0})
        assert unrealized == 0.0


class TestPositionPersistence:
    """Tests for position state persistence."""

    @pytest.fixture
    def mock_ib(self) -> MagicMock:
        """Create a mock IB instance."""
        return MagicMock()

    @pytest.fixture
    def temp_state_file(self) -> Path:
        """Create a temporary file for state persistence."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            return Path(f.name)

    async def test_positions_persisted_on_save(
        self,
        mock_ib: MagicMock,
        temp_state_file: Path,
    ) -> None:
        """Test that positions are saved to the state file."""
        settings = RiskSettings(
            state_persistence_path=str(temp_state_file),
            use_redis=False,
        )
        risk_manager = RiskManager(ib=mock_ib, settings=settings)

        # Create some positions
        buy = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        risk_manager.update_on_fill(buy)

        # Save state
        await risk_manager.save_state()

        # Read the file and verify positions are saved
        with temp_state_file.open("r") as f:
            data = json.load(f)

        assert "positions" in data
        assert data["positions"]["AAPL"] == 100.0
        assert "entry_prices" in data
        assert "AAPL" in data["entry_prices"]
        assert data["entry_prices"]["AAPL"] == [[150.0, 100.0]]

        temp_state_file.unlink(missing_ok=True)

    async def test_positions_loaded_on_startup(
        self,
        mock_ib: MagicMock,
        temp_state_file: Path,
    ) -> None:
        """Test that positions are loaded from the state file."""
        # Create state file with positions
        state_data = {
            "risk_state": {
                "current_daily_pnl": 500.0,
                "daily_pnl_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "open_position_count": 1,
                "last_updated": datetime.now(timezone.utc).isoformat(),
            },
            "positions": {"AAPL": 100.0, "MSFT": -50.0},
            "entry_prices": {
                "AAPL": [[150.0, 100.0]],
                "MSFT": [[400.0, 50.0]],
            },
            "realized_pnl": 1000.0,
        }
        with temp_state_file.open("w") as f:
            json.dump(state_data, f)

        settings = RiskSettings(
            state_persistence_path=str(temp_state_file),
            use_redis=False,
        )
        risk_manager = RiskManager(ib=mock_ib, settings=settings)
        await risk_manager.load_state()

        assert risk_manager.get_position("AAPL") == 100.0
        assert risk_manager.get_position("MSFT") == -50.0
        assert risk_manager.get_realized_pnl() == 1000.0
        assert risk_manager.current_daily_pnl == 500.0

        temp_state_file.unlink(missing_ok=True)

    async def test_positions_persist_across_restart(
        self,
        mock_ib: MagicMock,
        temp_state_file: Path,
    ) -> None:
        """Test full round-trip: open position, save, reload, verify."""
        settings = RiskSettings(
            state_persistence_path=str(temp_state_file),
            use_redis=False,
        )

        # First instance - create positions
        rm1 = RiskManager(ib=mock_ib, settings=settings)

        buy = ExecutionResult(
            success=True,
            order_id=1,
            symbol="AAPL",
            action=OrderAction.BUY,
            quantity=100,
            filled_quantity=100.0,
            avg_fill_price=150.0,
        )
        rm1.update_on_fill(buy)

        # Close some for realized P&L
        sell = ExecutionResult(
            success=True,
            order_id=2,
            symbol="AAPL",
            action=OrderAction.SELL,
            quantity=50,
            filled_quantity=50.0,
            avg_fill_price=160.0,
        )
        rm1.update_on_fill(sell)

        await rm1.save_state()

        # Second instance - should have same state
        rm2 = RiskManager(ib=mock_ib, settings=settings)
        await rm2.load_state()

        assert rm2.get_position("AAPL") == 50.0
        assert rm2.get_realized_pnl() == 500.0  # ($160 - $150) * 50
        assert rm2.current_daily_pnl == 500.0

        temp_state_file.unlink(missing_ok=True)

    async def test_backward_compatible_load(
        self,
        mock_ib: MagicMock,
        temp_state_file: Path,
    ) -> None:
        """Test loading old format state file without position data."""
        # Old format - just risk state
        old_state = {
            "current_daily_pnl": -200.0,
            "daily_pnl_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "open_position_count": 0,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }
        with temp_state_file.open("w") as f:
            json.dump(old_state, f)

        settings = RiskSettings(
            state_persistence_path=str(temp_state_file),
            use_redis=False,
        )
        risk_manager = RiskManager(ib=mock_ib, settings=settings)
        await risk_manager.load_state()

        # Should load daily P&L but have empty positions
        assert risk_manager.current_daily_pnl == -200.0
        assert risk_manager.get_all_positions() == {}
        assert risk_manager.get_realized_pnl() == 0.0

        temp_state_file.unlink(missing_ok=True)

