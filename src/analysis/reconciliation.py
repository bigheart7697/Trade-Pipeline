"""
Trade reconciliation and implementation shortfall analysis.

Reads audit.jsonl (decisions) and IBKR execution logs (fills) to calculate:
- Implementation Shortfall: (Execution Price - Arrival Price)
- Average slippage per trade
- Total commission paid
- Percentage of trades violating intended price by > 0.1%

Generates daily PDF/HTML reports with these metrics.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass
class TradeDecision:
    """
    Represents a trading decision from the audit log.

    The arrival price (price_at_trigger) is the price when the decision
    was made, used as the benchmark for implementation shortfall.
    """

    timestamp: datetime
    order_id: str | None
    symbol: str
    signal: str  # BUY, SELL, HOLD
    arrival_price: float  # price_at_trigger - the benchmark price
    intended_quantity: float | None = None

    # Risk check info
    risk_approved: bool = False
    risk_check_result: str = "SKIPPED"  # APPROVED, DENIED, SKIPPED

    # Raw audit event data for reference
    raw_data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_audit_event(cls, event: dict[str, Any]) -> TradeDecision | None:
        """
        Create a TradeDecision from an audit event dictionary.

        Args:
            event: Parsed audit.jsonl line.

        Returns:
            TradeDecision if valid, None if missing required fields.
        """
        # Parse timestamp
        timestamp_str = event.get("timestamp", "")
        try:
            if timestamp_str:
                timestamp = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
            else:
                timestamp = datetime.now(timezone.utc)
        except ValueError:
            timestamp = datetime.now(timezone.utc)

        # Get price (arrival price / price at trigger)
        arrival_price = event.get("price_at_trigger")
        if arrival_price is None:
            # Try alternative field names
            input_data = event.get("input_data", {})
            arrival_price = input_data.get("price_at_trigger") or input_data.get("price")

        if arrival_price is None:
            return None  # Can't calculate implementation shortfall without arrival price

        try:
            arrival_price = float(arrival_price)
        except (TypeError, ValueError):
            return None

        symbol = event.get("symbol", "")
        if not symbol:
            return None

        signal = event.get("signal", "UNKNOWN")
        if signal not in ("BUY", "SELL"):
            return None  # Only care about actionable signals

        return cls(
            timestamp=timestamp,
            order_id=event.get("order_id"),
            symbol=symbol,
            signal=signal,
            arrival_price=arrival_price,
            intended_quantity=event.get("execution_quantity"),
            risk_approved=event.get("risk_approved", False),
            risk_check_result=event.get("risk_check_result", "SKIPPED"),
            raw_data=event,
        )


@dataclass
class FillRecord:
    """
    Represents an execution fill from IBKR.

    Contains the actual execution price and quantity for a filled order.
    """

    timestamp: datetime
    order_id: str
    symbol: str
    action: str  # BUY or SELL
    execution_price: float
    filled_quantity: float
    commission: float = 0.0

    # Additional fill metadata
    exchange: str = ""
    perm_id: int = 0

    raw_data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_fill_log(cls, record: dict[str, Any]) -> FillRecord | None:
        """
        Create a FillRecord from a fill log entry.

        Supports multiple log formats:
        - IBKR FlexQuery XML exports (converted to JSON)
        - fills.jsonl from MockIBKR or custom logging
        - Audit events with execution data

        Args:
            record: Parsed fill record dictionary.

        Returns:
            FillRecord if valid, None otherwise.
        """
        # Parse timestamp
        timestamp_str = record.get("timestamp") or record.get("dateTime") or record.get("time")
        try:
            if timestamp_str:
                if isinstance(timestamp_str, str):
                    timestamp = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
                else:
                    timestamp = datetime.now(timezone.utc)
            else:
                timestamp = datetime.now(timezone.utc)
        except ValueError:
            timestamp = datetime.now(timezone.utc)

        # Get order ID
        order_id = str(
            record.get("order_id")
            or record.get("orderId")
            or record.get("ibOrderID")
            or ""
        )

        # Get symbol
        symbol = (
            record.get("symbol")
            or record.get("ticker")
            or record.get("underlyingSymbol")
            or ""
        )
        if not symbol:
            return None

        # Get action
        action = str(
            record.get("action")
            or record.get("side")
            or record.get("buySell")
            or ""
        ).upper()
        if action not in ("BUY", "SELL"):
            # Try to infer from quantity sign
            qty = record.get("quantity", 0)
            if isinstance(qty, (int, float)):
                action = "BUY" if qty > 0 else "SELL"
            else:
                return None

        # Get execution price
        execution_price = record.get("execution_price") or record.get("tradePrice") or record.get("price")
        if execution_price is None:
            return None

        try:
            execution_price = float(execution_price)
        except (TypeError, ValueError):
            return None

        # Get filled quantity
        filled_quantity = (
            record.get("filled_quantity")
            or record.get("quantity")
            or record.get("filledQuantity")
            or 0
        )
        try:
            filled_quantity = abs(float(filled_quantity))
        except (TypeError, ValueError):
            filled_quantity = 0.0

        # Get commission
        commission = record.get("commission") or record.get("ibCommission") or 0.0
        try:
            commission = abs(float(commission))
        except (TypeError, ValueError):
            commission = 0.0

        return cls(
            timestamp=timestamp,
            order_id=order_id,
            symbol=symbol,
            action=action,
            execution_price=execution_price,
            filled_quantity=filled_quantity,
            commission=commission,
            exchange=record.get("exchange", ""),
            perm_id=record.get("perm_id") or record.get("permId") or 0,
            raw_data=record,
        )

    @classmethod
    def from_audit_event(cls, event: dict[str, Any]) -> FillRecord | None:
        """
        Extract fill information from an audit event.

        Audit events with execution_status="FILLED" contain execution data.

        Args:
            event: Parsed audit.jsonl line.

        Returns:
            FillRecord if the event contains fill data, None otherwise.
        """
        # Only process filled executions
        if event.get("execution_status") != "FILLED":
            return None

        execution_price = event.get("execution_price")
        if execution_price is None:
            return None

        return cls.from_fill_log({
            "timestamp": event.get("timestamp"),
            "order_id": event.get("order_id"),
            "symbol": event.get("symbol"),
            "action": event.get("signal"),
            "execution_price": execution_price,
            "quantity": event.get("execution_quantity"),
            "commission": event.get("commission", 0),
        })


@dataclass
class ReconciledTrade:
    """
    A matched decision-fill pair with calculated metrics.
    """

    decision: TradeDecision
    fill: FillRecord

    @property
    def implementation_shortfall(self) -> float:
        """
        Calculate implementation shortfall in price terms.

        Implementation Shortfall = Execution Price - Arrival Price

        For BUY orders: positive means we paid more than expected (slippage)
        For SELL orders: positive means we received more than expected (favorable)
                        negative means we received less (slippage)

        Returns:
            Implementation shortfall in absolute price terms.
        """
        return self.fill.execution_price - self.decision.arrival_price

    @property
    def implementation_shortfall_pct(self) -> float:
        """
        Calculate implementation shortfall as a percentage.

        Returns:
            Implementation shortfall as percentage of arrival price.
        """
        if self.decision.arrival_price == 0:
            return 0.0
        return (self.implementation_shortfall / self.decision.arrival_price) * 100

    @property
    def slippage(self) -> float:
        """
        Calculate slippage (always represents cost/adverse movement).

        For BUY: positive shortfall = slippage (paid more)
        For SELL: negative shortfall = slippage (received less)

        Returns:
            Slippage in absolute price terms (always positive for adverse).
        """
        shortfall = self.implementation_shortfall
        if self.decision.signal == "BUY":
            return shortfall  # Positive = bad for buys
        else:
            return -shortfall  # Negative shortfall = bad for sells

    @property
    def slippage_pct(self) -> float:
        """
        Calculate slippage as a percentage.

        Returns:
            Slippage as percentage (positive = adverse).
        """
        if self.decision.arrival_price == 0:
            return 0.0
        return (self.slippage / self.decision.arrival_price) * 100

    @property
    def violates_threshold(self) -> bool:
        """
        Check if this trade violated the intended price by > 0.1%.

        Returns:
            True if slippage exceeds 0.1% (10 basis points).
        """
        return abs(self.slippage_pct) > 0.1


@dataclass
class ReconciliationReport:
    """
    Complete reconciliation report with all metrics.
    """

    report_date: date
    generated_at: datetime

    # Trade counts
    total_decisions: int = 0
    total_fills: int = 0
    matched_trades: int = 0
    unmatched_decisions: int = 0
    unmatched_fills: int = 0

    # Reconciled trades
    trades: list[ReconciledTrade] = field(default_factory=list)

    # Metrics
    avg_slippage: float = 0.0  # Average slippage in price terms
    avg_slippage_pct: float = 0.0  # Average slippage as percentage
    total_commission: float = 0.0
    violation_count: int = 0
    violation_pct: float = 0.0

    # Breakdown by symbol
    symbol_metrics: dict[str, dict[str, float]] = field(default_factory=dict)

    # Lists for unmatched items
    unmatched_decision_list: list[TradeDecision] = field(default_factory=list)
    unmatched_fill_list: list[FillRecord] = field(default_factory=list)


class TradeReconciler:
    """
    Reconciles trading decisions from audit.jsonl with IBKR execution fills.

    Matches trades by order_id and symbol, calculates implementation shortfall,
    and generates comprehensive reports.

    Example:
        >>> reconciler = TradeReconciler()
        >>> report = reconciler.reconcile(
        ...     audit_path="logs/audit.jsonl",
        ...     fills_path="logs/fills.jsonl",
        ...     report_date=date.today(),
        ... )
        >>> print(f"Average slippage: {report.avg_slippage_pct:.4f}%")
    """

    def __init__(self, log_dir: Path | str | None = None) -> None:
        """
        Initialize the reconciler.

        Args:
            log_dir: Default directory for log files. If None, uses 'logs/'.
        """
        self._log_dir = Path(log_dir) if log_dir else Path("logs")

    def read_audit_log(
        self,
        path: Path | str | None = None,
        report_date: date | None = None,
    ) -> list[TradeDecision]:
        """
        Read and parse the audit.jsonl file.

        Args:
            path: Path to audit.jsonl. Defaults to logs/audit.jsonl.
            report_date: If provided, filter to only this date's trades.

        Returns:
            List of parsed TradeDecision objects.
        """
        audit_path = Path(path) if path else self._log_dir / "audit.jsonl"

        decisions: list[TradeDecision] = []

        if not audit_path.exists():
            logger.warning(f"Audit log not found: {audit_path}")
            return decisions

        logger.info(f"Reading audit log: {audit_path}")

        with open(audit_path, encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    event = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid JSON at line {line_num}: {e}")
                    continue

                decision = TradeDecision.from_audit_event(event)
                if decision is None:
                    continue

                # Filter by date if specified
                if report_date and decision.timestamp.date() != report_date:
                    continue

                decisions.append(decision)

        logger.info(f"Parsed {len(decisions)} trade decisions from audit log")
        return decisions

    def read_fills_log(
        self,
        path: Path | str | None = None,
        report_date: date | None = None,
    ) -> list[FillRecord]:
        """
        Read and parse IBKR fill records.

        Supports multiple sources:
        - fills.jsonl (dedicated fill log)
        - audit.jsonl (extracts fill data from executed trades)

        Args:
            path: Path to fills log. Defaults to logs/fills.jsonl.
            report_date: If provided, filter to only this date's fills.

        Returns:
            List of parsed FillRecord objects.
        """
        fills: list[FillRecord] = []

        # Try dedicated fills log first
        fills_path = Path(path) if path else self._log_dir / "fills.jsonl"

        if fills_path.exists():
            logger.info(f"Reading fills log: {fills_path}")
            with open(fills_path, encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON at line {line_num}: {e}")
                        continue

                    fill = FillRecord.from_fill_log(record)
                    if fill is None:
                        continue

                    # Filter by date if specified
                    if report_date and fill.timestamp.date() != report_date:
                        continue

                    fills.append(fill)

            logger.info(f"Parsed {len(fills)} fills from fills log")
        else:
            # Fall back to extracting from audit.jsonl
            logger.info("No fills.jsonl found, extracting fills from audit.jsonl")
            audit_path = self._log_dir / "audit.jsonl"

            if audit_path.exists():
                with open(audit_path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue

                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        fill = FillRecord.from_audit_event(event)
                        if fill is None:
                            continue

                        # Filter by date if specified
                        if report_date and fill.timestamp.date() != report_date:
                            continue

                        fills.append(fill)

                logger.info(f"Extracted {len(fills)} fills from audit log")

        return fills

    def match_trades(
        self,
        decisions: list[TradeDecision],
        fills: list[FillRecord],
    ) -> tuple[list[ReconciledTrade], list[TradeDecision], list[FillRecord]]:
        """
        Match decisions with fills.

        Matching strategy:
        1. First try to match by order_id
        2. Fall back to matching by symbol + close timestamp

        Args:
            decisions: List of trade decisions.
            fills: List of execution fills.

        Returns:
            Tuple of (matched_trades, unmatched_decisions, unmatched_fills).
        """
        matched: list[ReconciledTrade] = []
        unmatched_decisions = list(decisions)
        unmatched_fills = list(fills)

        # Build fill lookup by order_id
        fills_by_order_id: dict[str, list[FillRecord]] = {}
        for fill in fills:
            if fill.order_id:
                fills_by_order_id.setdefault(fill.order_id, []).append(fill)

        # Build fill lookup by symbol
        fills_by_symbol: dict[str, list[FillRecord]] = {}
        for fill in fills:
            fills_by_symbol.setdefault(fill.symbol, []).append(fill)

        # Match by order_id first
        for decision in decisions[:]:
            if decision.order_id and decision.order_id in fills_by_order_id:
                fill_candidates = fills_by_order_id[decision.order_id]
                for fill in fill_candidates:
                    if fill.symbol == decision.symbol and fill in unmatched_fills:
                        matched.append(ReconciledTrade(decision=decision, fill=fill))
                        unmatched_decisions.remove(decision)
                        unmatched_fills.remove(fill)
                        break

        # Match remaining by symbol + close timestamp (within 5 seconds)
        for decision in unmatched_decisions[:]:
            if decision.symbol not in fills_by_symbol:
                continue

            best_fill: FillRecord | None = None
            best_time_diff = float("inf")

            for fill in fills_by_symbol[decision.symbol]:
                if fill not in unmatched_fills:
                    continue
                if fill.action != decision.signal:
                    continue

                time_diff = abs((fill.timestamp - decision.timestamp).total_seconds())
                if time_diff < 5.0 and time_diff < best_time_diff:
                    best_fill = fill
                    best_time_diff = time_diff

            if best_fill is not None:
                matched.append(ReconciledTrade(decision=decision, fill=best_fill))
                unmatched_decisions.remove(decision)
                unmatched_fills.remove(best_fill)

        logger.info(
            f"Matched {len(matched)} trades, "
            f"{len(unmatched_decisions)} unmatched decisions, "
            f"{len(unmatched_fills)} unmatched fills"
        )

        return matched, unmatched_decisions, unmatched_fills

    def calculate_metrics(
        self,
        trades: list[ReconciledTrade],
    ) -> dict[str, Any]:
        """
        Calculate aggregate metrics from reconciled trades.

        Args:
            trades: List of matched trades.

        Returns:
            Dictionary of metrics.
        """
        if not trades:
            return {
                "avg_slippage": 0.0,
                "avg_slippage_pct": 0.0,
                "total_commission": 0.0,
                "violation_count": 0,
                "violation_pct": 0.0,
                "symbol_metrics": {},
            }

        slippages = [t.slippage for t in trades]
        slippage_pcts = [t.slippage_pct for t in trades]
        commissions = [t.fill.commission for t in trades]
        violations = [t for t in trades if t.violates_threshold]

        # Per-symbol metrics
        symbol_metrics: dict[str, dict[str, float]] = {}
        symbols = {t.decision.symbol for t in trades}

        for symbol in symbols:
            symbol_trades = [t for t in trades if t.decision.symbol == symbol]
            symbol_slippages = [t.slippage_pct for t in symbol_trades]
            symbol_commissions = [t.fill.commission for t in symbol_trades]
            symbol_violations = [t for t in symbol_trades if t.violates_threshold]

            symbol_metrics[symbol] = {
                "trade_count": len(symbol_trades),
                "avg_slippage_pct": statistics.mean(symbol_slippages) if symbol_slippages else 0.0,
                "total_commission": sum(symbol_commissions),
                "violation_count": len(symbol_violations),
                "violation_pct": (len(symbol_violations) / len(symbol_trades) * 100)
                if symbol_trades
                else 0.0,
            }

        return {
            "avg_slippage": statistics.mean(slippages) if slippages else 0.0,
            "avg_slippage_pct": statistics.mean(slippage_pcts) if slippage_pcts else 0.0,
            "total_commission": sum(commissions),
            "violation_count": len(violations),
            "violation_pct": (len(violations) / len(trades) * 100) if trades else 0.0,
            "symbol_metrics": symbol_metrics,
        }

    def reconcile(
        self,
        audit_path: Path | str | None = None,
        fills_path: Path | str | None = None,
        report_date: date | None = None,
    ) -> ReconciliationReport:
        """
        Perform full reconciliation and generate a report.

        Args:
            audit_path: Path to audit.jsonl.
            fills_path: Path to fills.jsonl.
            report_date: Date to generate report for. Defaults to today.

        Returns:
            Complete ReconciliationReport with all metrics.
        """
        report_date = report_date or date.today()

        logger.info(f"Starting reconciliation for {report_date}")

        # Read data
        decisions = self.read_audit_log(audit_path, report_date)
        fills = self.read_fills_log(fills_path, report_date)

        # Match trades
        matched, unmatched_decisions, unmatched_fills = self.match_trades(decisions, fills)

        # Calculate metrics
        metrics = self.calculate_metrics(matched)

        # Build report
        report = ReconciliationReport(
            report_date=report_date,
            generated_at=datetime.now(timezone.utc),
            total_decisions=len(decisions),
            total_fills=len(fills),
            matched_trades=len(matched),
            unmatched_decisions=len(unmatched_decisions),
            unmatched_fills=len(unmatched_fills),
            trades=matched,
            avg_slippage=metrics["avg_slippage"],
            avg_slippage_pct=metrics["avg_slippage_pct"],
            total_commission=metrics["total_commission"],
            violation_count=metrics["violation_count"],
            violation_pct=metrics["violation_pct"],
            symbol_metrics=metrics["symbol_metrics"],
            unmatched_decision_list=unmatched_decisions,
            unmatched_fill_list=unmatched_fills,
        )

        logger.success(
            f"Reconciliation complete: {report.matched_trades} matched trades, "
            f"avg slippage {report.avg_slippage_pct:.4f}%, "
            f"{report.violation_pct:.1f}% violations"
        )

        return report


# =============================================================================
# Report Generation
# =============================================================================

_HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Trade Reconciliation Report - {{ report_date }}</title>
    <style>
        :root {
            --bg-primary: #0f1419;
            --bg-secondary: #1a1f26;
            --bg-tertiary: #242b33;
            --accent-cyan: #00d4aa;
            --accent-magenta: #ff6b9d;
            --accent-amber: #ffb347;
            --text-primary: #e7e9ea;
            --text-secondary: #8b98a5;
            --border-color: #2f3b47;
            --success: #00d4aa;
            --warning: #ffb347;
            --danger: #ff6b9d;
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'JetBrains Mono', 'Fira Code', 'SF Mono', monospace;
            background: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
            min-height: 100vh;
        }

        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem;
        }

        header {
            background: linear-gradient(135deg, var(--bg-secondary) 0%, var(--bg-tertiary) 100%);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 2rem;
            margin-bottom: 2rem;
            position: relative;
            overflow: hidden;
        }

        header::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, var(--accent-cyan), var(--accent-magenta));
        }

        h1 {
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(135deg, var(--accent-cyan), var(--accent-magenta));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.5rem;
        }

        .subtitle {
            color: var(--text-secondary);
            font-size: 0.9rem;
        }

        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2rem;
        }

        .metric-card {
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.5rem;
            transition: transform 0.2s, box-shadow 0.2s;
        }

        .metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
        }

        .metric-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-secondary);
            margin-bottom: 0.5rem;
        }

        .metric-value {
            font-size: 2rem;
            font-weight: 700;
        }

        .metric-value.positive { color: var(--success); }
        .metric-value.negative { color: var(--danger); }
        .metric-value.warning { color: var(--warning); }
        .metric-value.neutral { color: var(--text-primary); }

        .metric-detail {
            font-size: 0.8rem;
            color: var(--text-secondary);
            margin-top: 0.5rem;
        }

        section {
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 2rem;
        }

        h2 {
            font-size: 1.25rem;
            font-weight: 600;
            margin-bottom: 1rem;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid var(--border-color);
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        h2::before {
            content: '◆';
            color: var(--accent-cyan);
        }

        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
        }

        th, td {
            padding: 0.75rem 1rem;
            text-align: left;
            border-bottom: 1px solid var(--border-color);
        }

        th {
            background: var(--bg-tertiary);
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.7rem;
            letter-spacing: 0.05em;
            color: var(--text-secondary);
        }

        tr:hover {
            background: var(--bg-tertiary);
        }

        .badge {
            display: inline-block;
            padding: 0.25rem 0.5rem;
            border-radius: 4px;
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
        }

        .badge-buy {
            background: rgba(0, 212, 170, 0.15);
            color: var(--success);
            border: 1px solid var(--success);
        }

        .badge-sell {
            background: rgba(255, 107, 157, 0.15);
            color: var(--danger);
            border: 1px solid var(--danger);
        }

        .badge-violation {
            background: rgba(255, 179, 71, 0.15);
            color: var(--warning);
            border: 1px solid var(--warning);
        }

        .value-positive { color: var(--success); }
        .value-negative { color: var(--danger); }

        .summary-row {
            background: var(--bg-tertiary);
            font-weight: 600;
        }

        footer {
            text-align: center;
            padding: 2rem;
            color: var(--text-secondary);
            font-size: 0.8rem;
        }

        .no-data {
            text-align: center;
            padding: 3rem;
            color: var(--text-secondary);
        }

        .symbol-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 1rem;
        }

        .symbol-card {
            background: var(--bg-tertiary);
            border-radius: 8px;
            padding: 1rem;
        }

        .symbol-name {
            font-weight: 600;
            font-size: 1rem;
            color: var(--accent-cyan);
            margin-bottom: 0.5rem;
        }

        .symbol-stat {
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            padding: 0.25rem 0;
        }

        .symbol-stat-label {
            color: var(--text-secondary);
        }

        @media print {
            body {
                background: white;
                color: black;
            }
            .metric-card, section {
                border: 1px solid #ddd;
                break-inside: avoid;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Trade Reconciliation Report</h1>
            <p class="subtitle">
                Report Date: {{ report_date }} | Generated: {{ generated_at }}
            </p>
        </header>

        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Total Matched Trades</div>
                <div class="metric-value neutral">{{ matched_trades }}</div>
                <div class="metric-detail">
                    {{ total_decisions }} decisions / {{ total_fills }} fills
                </div>
            </div>

            <div class="metric-card">
                <div class="metric-label">Average Slippage</div>
                <div class="metric-value {{ 'negative' if avg_slippage_pct > 0 else 'positive' }}">
                    {{ "%.4f" % avg_slippage_pct }}%
                </div>
                <div class="metric-detail">
                    ${{ "%.4f" % avg_slippage }} per trade
                </div>
            </div>

            <div class="metric-card">
                <div class="metric-label">Total Commission</div>
                <div class="metric-value neutral">${{ "%.2f" % total_commission }}</div>
                <div class="metric-detail">
                    Across all {{ matched_trades }} trades
                </div>
            </div>

            <div class="metric-card">
                <div class="metric-label">Threshold Violations</div>
                <div class="metric-value {{ 'warning' if violation_pct > 0 else 'positive' }}">
                    {{ "%.1f" % violation_pct }}%
                </div>
                <div class="metric-detail">
                    {{ violation_count }} trades exceeded ±0.1% slippage
                </div>
            </div>
        </div>

        {% if symbol_metrics %}
        <section>
            <h2>Performance by Symbol</h2>
            <div class="symbol-grid">
                {% for symbol, metrics in symbol_metrics.items() %}
                <div class="symbol-card">
                    <div class="symbol-name">{{ symbol }}</div>
                    <div class="symbol-stat">
                        <span class="symbol-stat-label">Trades</span>
                        <span>{{ metrics.trade_count | int }}</span>
                    </div>
                    <div class="symbol-stat">
                        <span class="symbol-stat-label">Avg Slippage</span>
                        <span class="{{ 'value-negative' if metrics.avg_slippage_pct > 0 else 'value-positive' }}">
                            {{ "%.4f" % metrics.avg_slippage_pct }}%
                        </span>
                    </div>
                    <div class="symbol-stat">
                        <span class="symbol-stat-label">Commission</span>
                        <span>${{ "%.2f" % metrics.total_commission }}</span>
                    </div>
                    <div class="symbol-stat">
                        <span class="symbol-stat-label">Violations</span>
                        <span class="{{ 'value-negative' if metrics.violation_count > 0 else '' }}">
                            {{ metrics.violation_count | int }}
                        </span>
                    </div>
                </div>
                {% endfor %}
            </div>
        </section>
        {% endif %}

        <section>
            <h2>Trade Details</h2>
            {% if trades %}
            <table>
                <thead>
                    <tr>
                        <th>Time</th>
                        <th>Symbol</th>
                        <th>Side</th>
                        <th>Arrival Price</th>
                        <th>Exec Price</th>
                        <th>Shortfall</th>
                        <th>Slippage %</th>
                        <th>Commission</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody>
                    {% for trade in trades %}
                    <tr>
                        <td>{{ trade.decision.timestamp.strftime('%H:%M:%S') }}</td>
                        <td><strong>{{ trade.decision.symbol }}</strong></td>
                        <td>
                            <span class="badge badge-{{ trade.decision.signal | lower }}">
                                {{ trade.decision.signal }}
                            </span>
                        </td>
                        <td>${{ "%.4f" % trade.decision.arrival_price }}</td>
                        <td>${{ "%.4f" % trade.fill.execution_price }}</td>
                        <td class="{{ 'value-negative' if trade.implementation_shortfall > 0 else 'value-positive' }}">
                            ${{ "%.4f" % trade.implementation_shortfall }}
                        </td>
                        <td class="{{ 'value-negative' if trade.slippage_pct > 0 else 'value-positive' }}">
                            {{ "%.4f" % trade.slippage_pct }}%
                        </td>
                        <td>${{ "%.4f" % trade.fill.commission }}</td>
                        <td>
                            {% if trade.violates_threshold %}
                            <span class="badge badge-violation">VIOLATION</span>
                            {% else %}
                            <span style="color: var(--success);">✓</span>
                            {% endif %}
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
            {% else %}
            <div class="no-data">
                No matched trades found for this date.
            </div>
            {% endif %}
        </section>

        {% if unmatched_decisions or unmatched_fills %}
        <section>
            <h2>Unmatched Records</h2>
            
            {% if unmatched_decisions %}
            <h3 style="margin: 1rem 0 0.5rem; font-size: 1rem; color: var(--accent-amber);">
                Unmatched Decisions ({{ unmatched_decisions | length }})
            </h3>
            <table>
                <thead>
                    <tr>
                        <th>Time</th>
                        <th>Symbol</th>
                        <th>Side</th>
                        <th>Order ID</th>
                        <th>Arrival Price</th>
                    </tr>
                </thead>
                <tbody>
                    {% for d in unmatched_decisions[:20] %}
                    <tr>
                        <td>{{ d.timestamp.strftime('%H:%M:%S') }}</td>
                        <td>{{ d.symbol }}</td>
                        <td>{{ d.signal }}</td>
                        <td>{{ d.order_id or '-' }}</td>
                        <td>${{ "%.4f" % d.arrival_price }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
            {% endif %}

            {% if unmatched_fills %}
            <h3 style="margin: 1.5rem 0 0.5rem; font-size: 1rem; color: var(--accent-amber);">
                Unmatched Fills ({{ unmatched_fills | length }})
            </h3>
            <table>
                <thead>
                    <tr>
                        <th>Time</th>
                        <th>Symbol</th>
                        <th>Side</th>
                        <th>Order ID</th>
                        <th>Exec Price</th>
                        <th>Quantity</th>
                    </tr>
                </thead>
                <tbody>
                    {% for f in unmatched_fills[:20] %}
                    <tr>
                        <td>{{ f.timestamp.strftime('%H:%M:%S') }}</td>
                        <td>{{ f.symbol }}</td>
                        <td>{{ f.action }}</td>
                        <td>{{ f.order_id or '-' }}</td>
                        <td>${{ "%.4f" % f.execution_price }}</td>
                        <td>{{ f.filled_quantity }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
            {% endif %}
        </section>
        {% endif %}

        <footer>
            <p>Trade Pipeline Reconciliation Report</p>
            <p>Generated by src.analysis.reconciliation</p>
        </footer>
    </div>
</body>
</html>
"""


def generate_html_report(
    report: ReconciliationReport,
    output_path: Path | str | None = None,
) -> Path:
    """
    Generate an HTML report from reconciliation results.

    Args:
        report: The reconciliation report to render.
        output_path: Path for output file. Defaults to logs/reconciliation_YYYY-MM-DD.html.

    Returns:
        Path to the generated HTML file.
    """
    try:
        from jinja2 import Template
    except ImportError:
        # Fallback: basic string formatting if Jinja2 not available
        logger.warning("Jinja2 not installed, using basic template rendering")
        return _generate_html_report_basic(report, output_path)

    template = Template(_HTML_TEMPLATE)

    html_content = template.render(
        report_date=report.report_date.isoformat(),
        generated_at=report.generated_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
        matched_trades=report.matched_trades,
        total_decisions=report.total_decisions,
        total_fills=report.total_fills,
        avg_slippage=report.avg_slippage,
        avg_slippage_pct=report.avg_slippage_pct,
        total_commission=report.total_commission,
        violation_count=report.violation_count,
        violation_pct=report.violation_pct,
        symbol_metrics=report.symbol_metrics,
        trades=report.trades,
        unmatched_decisions=report.unmatched_decision_list,
        unmatched_fills=report.unmatched_fill_list,
    )

    # Determine output path
    if output_path is None:
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        output_path = log_dir / f"reconciliation_{report.report_date.isoformat()}.html"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    logger.success(f"HTML report generated: {output_path}")
    return output_path


def _generate_html_report_basic(
    report: ReconciliationReport,
    output_path: Path | str | None = None,
) -> Path:
    """Basic HTML report generation without Jinja2."""
    # Simplified template with manual string formatting
    trades_html = ""
    for trade in report.trades:
        violation_badge = '<span class="badge badge-violation">VIOLATION</span>' if trade.violates_threshold else '<span style="color: var(--success);">✓</span>'
        slippage_class = "value-negative" if trade.slippage_pct > 0 else "value-positive"
        shortfall_class = "value-negative" if trade.implementation_shortfall > 0 else "value-positive"

        trades_html += f"""
        <tr>
            <td>{trade.decision.timestamp.strftime('%H:%M:%S')}</td>
            <td><strong>{trade.decision.symbol}</strong></td>
            <td><span class="badge badge-{trade.decision.signal.lower()}">{trade.decision.signal}</span></td>
            <td>${trade.decision.arrival_price:.4f}</td>
            <td>${trade.fill.execution_price:.4f}</td>
            <td class="{shortfall_class}">${trade.implementation_shortfall:.4f}</td>
            <td class="{slippage_class}">{trade.slippage_pct:.4f}%</td>
            <td>${trade.fill.commission:.4f}</td>
            <td>{violation_badge}</td>
        </tr>
        """

    # Build symbol metrics HTML
    symbol_html = ""
    for symbol, metrics in report.symbol_metrics.items():
        slippage_class = "value-negative" if metrics["avg_slippage_pct"] > 0 else "value-positive"
        violation_class = "value-negative" if metrics["violation_count"] > 0 else ""
        symbol_html += f"""
        <div class="symbol-card">
            <div class="symbol-name">{symbol}</div>
            <div class="symbol-stat"><span class="symbol-stat-label">Trades</span><span>{int(metrics['trade_count'])}</span></div>
            <div class="symbol-stat"><span class="symbol-stat-label">Avg Slippage</span><span class="{slippage_class}">{metrics['avg_slippage_pct']:.4f}%</span></div>
            <div class="symbol-stat"><span class="symbol-stat-label">Commission</span><span>${metrics['total_commission']:.2f}</span></div>
            <div class="symbol-stat"><span class="symbol-stat-label">Violations</span><span class="{violation_class}">{int(metrics['violation_count'])}</span></div>
        </div>
        """

    slippage_class = "negative" if report.avg_slippage_pct > 0 else "positive"
    violation_class = "warning" if report.violation_pct > 0 else "positive"

    html_content = _HTML_TEMPLATE.replace("{{ report_date }}", report.report_date.isoformat())
    html_content = html_content.replace("{{ generated_at }}", report.generated_at.strftime("%Y-%m-%d %H:%M:%S UTC"))
    html_content = html_content.replace("{{ matched_trades }}", str(report.matched_trades))
    html_content = html_content.replace("{{ total_decisions }}", str(report.total_decisions))
    html_content = html_content.replace("{{ total_fills }}", str(report.total_fills))

    # Note: This basic version doesn't handle all Jinja2 syntax
    # A proper implementation would use regex or a simple parser

    if output_path is None:
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        output_path = log_dir / f"reconciliation_{report.report_date.isoformat()}.html"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write a minimal version
    minimal_html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Trade Reconciliation Report - {report.report_date}</title>
    <style>body {{ font-family: monospace; background: #0f1419; color: #e7e9ea; padding: 2rem; }}</style>
</head>
<body>
    <h1>Trade Reconciliation Report</h1>
    <p>Date: {report.report_date} | Generated: {report.generated_at}</p>
    <h2>Summary</h2>
    <ul>
        <li>Matched Trades: {report.matched_trades}</li>
        <li>Average Slippage: {report.avg_slippage_pct:.4f}%</li>
        <li>Total Commission: ${report.total_commission:.2f}</li>
        <li>Violations (>0.1%): {report.violation_count} ({report.violation_pct:.1f}%)</li>
    </ul>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(minimal_html)

    logger.warning(f"Basic HTML report generated (install jinja2 for full report): {output_path}")
    return output_path


def generate_pdf_report(
    report: ReconciliationReport,
    output_path: Path | str | None = None,
) -> Path | None:
    """
    Generate a PDF report from reconciliation results.

    Requires weasyprint or wkhtmltopdf to be installed.

    Args:
        report: The reconciliation report to render.
        output_path: Path for output file. Defaults to logs/reconciliation_YYYY-MM-DD.pdf.

    Returns:
        Path to the generated PDF file, or None if PDF generation is not available.
    """
    # First generate HTML
    if output_path is None:
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        pdf_path = log_dir / f"reconciliation_{report.report_date.isoformat()}.pdf"
    else:
        pdf_path = Path(output_path)

    html_path = pdf_path.with_suffix(".html")
    generate_html_report(report, html_path)

    # Try weasyprint first
    try:
        from weasyprint import HTML

        HTML(filename=str(html_path)).write_pdf(str(pdf_path))
        logger.success(f"PDF report generated: {pdf_path}")
        return pdf_path
    except ImportError:
        logger.debug("weasyprint not installed, trying alternative methods")
    except Exception as e:
        logger.warning(f"weasyprint failed: {e}")

    # Try pdfkit (wkhtmltopdf wrapper)
    try:
        import pdfkit

        pdfkit.from_file(str(html_path), str(pdf_path))
        logger.success(f"PDF report generated: {pdf_path}")
        return pdf_path
    except ImportError:
        logger.debug("pdfkit not installed")
    except Exception as e:
        logger.warning(f"pdfkit failed: {e}")

    logger.warning(
        "PDF generation not available. Install weasyprint or pdfkit for PDF support. "
        f"HTML report available at: {html_path}"
    )
    return None


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """
    Command-line entry point for reconciliation.

    Usage:
        python -m src.analysis.reconciliation [--date YYYY-MM-DD] [--output DIR]
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate trade reconciliation report",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Report date (YYYY-MM-DD). Defaults to today.",
    )
    parser.add_argument(
        "--audit",
        type=str,
        default=None,
        help="Path to audit.jsonl file.",
    )
    parser.add_argument(
        "--fills",
        type=str,
        default=None,
        help="Path to fills.jsonl file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for reports.",
    )
    parser.add_argument(
        "--format",
        choices=["html", "pdf", "both"],
        default="html",
        help="Report format (default: html).",
    )

    args = parser.parse_args()

    # Parse date
    report_date = None
    if args.date:
        try:
            report_date = date.fromisoformat(args.date)
        except ValueError:
            logger.error(f"Invalid date format: {args.date}. Use YYYY-MM-DD.")
            return

    # Run reconciliation
    reconciler = TradeReconciler(log_dir=args.output or "logs")
    report = reconciler.reconcile(
        audit_path=args.audit,
        fills_path=args.fills,
        report_date=report_date,
    )

    # Generate reports
    output_dir = Path(args.output) if args.output else Path("logs")

    if args.format in ("html", "both"):
        html_path = output_dir / f"reconciliation_{report.report_date.isoformat()}.html"
        generate_html_report(report, html_path)

    if args.format in ("pdf", "both"):
        pdf_path = output_dir / f"reconciliation_{report.report_date.isoformat()}.pdf"
        generate_pdf_report(report, pdf_path)

    # Print summary
    print(f"\n{'='*60}")
    print(f"RECONCILIATION SUMMARY - {report.report_date}")
    print(f"{'='*60}")
    print(f"Matched Trades:     {report.matched_trades}")
    print(f"Average Slippage:   {report.avg_slippage_pct:+.4f}%")
    print(f"Total Commission:   ${report.total_commission:.2f}")
    print(f"Violations (>0.1%): {report.violation_count} ({report.violation_pct:.1f}%)")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

