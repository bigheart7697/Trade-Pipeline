"""
Trade analysis and reconciliation module.

Provides tools for:
- Reconciliation between audit decisions and IBKR execution fills
- Implementation shortfall calculation
- Daily trade performance reporting
- Monte Carlo Risk of Ruin analysis
"""

from __future__ import annotations

from src.analysis.monte_carlo import (
    MonteCarloAnalyzer,
    MonteCarloResults,
    run_monte_carlo_analysis,
)
from src.analysis.reconciliation import (
    FillRecord,
    ReconciliationReport,
    TradeDecision,
    TradeReconciler,
    generate_html_report,
    generate_pdf_report,
)

__all__ = [
    # Monte Carlo analysis
    "MonteCarloAnalyzer",
    "MonteCarloResults",
    "run_monte_carlo_analysis",
    # Reconciliation
    "FillRecord",
    "ReconciliationReport",
    "TradeDecision",
    "TradeReconciler",
    "generate_html_report",
    "generate_pdf_report",
]

