"""
Monte Carlo simulation for Risk of Ruin analysis.

Performs Monte Carlo simulations by shuffling trade order to estimate
the probability of account ruin (hitting a specified drawdown threshold).

Example:
    >>> analyzer = MonteCarloAnalyzer(ruin_threshold=-0.50)
    >>> results = analyzer.analyze("backtest_results.json", simulations=1000)
    >>> print(f"Risk of Ruin: {results.risk_of_ruin:.2%}")
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass
class MonteCarloResults:
    """
    Results from Monte Carlo risk of ruin analysis.
    
    Attributes:
        simulations: Number of simulations run.
        ruin_threshold: Drawdown threshold that defines ruin (e.g., -0.50 for -50%).
        risk_of_ruin: Probability of hitting ruin threshold (0.0 to 1.0).
        ruin_count: Number of simulations that hit ruin.
        median_max_drawdown: Median maximum drawdown across all simulations.
        avg_max_drawdown: Average maximum drawdown across all simulations.
        worst_drawdown: Worst drawdown observed across all simulations.
        best_final_equity_pct: Best final equity change percentage.
        worst_final_equity_pct: Worst final equity change percentage.
        median_final_equity_pct: Median final equity change percentage.
        percentile_5_drawdown: 5th percentile drawdown (95% of cases better).
        percentile_95_drawdown: 95th percentile drawdown (5% of cases worse).
        original_trade_count: Number of trades in original backtest.
        original_total_return: Total return from original backtest sequence.
        simulation_details: Optional list of per-simulation stats.
        generated_at: Timestamp when analysis was performed.
    """
    
    simulations: int
    ruin_threshold: float
    risk_of_ruin: float
    ruin_count: int
    
    # Drawdown statistics
    median_max_drawdown: float
    avg_max_drawdown: float
    worst_drawdown: float
    percentile_5_drawdown: float
    percentile_95_drawdown: float
    
    # Final equity statistics
    best_final_equity_pct: float
    worst_final_equity_pct: float
    median_final_equity_pct: float
    
    # Original backtest info
    original_trade_count: int
    original_total_return: float
    
    # Metadata
    generated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    simulation_details: list[dict[str, float]] = field(default_factory=list)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert results to dictionary for JSON serialization."""
        return {
            "simulations": self.simulations,
            "ruin_threshold": self.ruin_threshold,
            "risk_of_ruin": self.risk_of_ruin,
            "ruin_count": self.ruin_count,
            "median_max_drawdown": self.median_max_drawdown,
            "avg_max_drawdown": self.avg_max_drawdown,
            "worst_drawdown": self.worst_drawdown,
            "percentile_5_drawdown": self.percentile_5_drawdown,
            "percentile_95_drawdown": self.percentile_95_drawdown,
            "best_final_equity_pct": self.best_final_equity_pct,
            "worst_final_equity_pct": self.worst_final_equity_pct,
            "median_final_equity_pct": self.median_final_equity_pct,
            "original_trade_count": self.original_trade_count,
            "original_total_return": self.original_total_return,
            "generated_at": self.generated_at.isoformat(),
        }
    
    def save(self, path: str | Path) -> Path:
        """
        Save results to JSON file.
        
        Args:
            path: Output file path.
            
        Returns:
            Path to saved file.
        """
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        
        logger.info(f"Monte Carlo results saved to {output_path}")
        return output_path


class MonteCarloAnalyzer:
    """
    Monte Carlo analyzer for estimating Risk of Ruin.
    
    Shuffles the order of historical trades to simulate different
    possible sequences and calculates the probability of hitting
    a specified drawdown threshold (ruin).
    
    The analysis assumes:
    - Each trade's P&L is independent
    - Trade sizes remain constant
    - No compounding effects (linear equity curve)
    
    Example:
        >>> analyzer = MonteCarloAnalyzer(ruin_threshold=-0.50)
        >>> results = analyzer.analyze("backtest_results.json")
        >>> print(f"Risk of Ruin: {results.risk_of_ruin:.2%}")
        >>> 
        >>> # With custom simulations count
        >>> results = analyzer.analyze(trades_data, simulations=5000)
    """
    
    DEFAULT_SIMULATIONS: int = 1000
    DEFAULT_RUIN_THRESHOLD: float = -0.50  # -50% drawdown
    
    def __init__(
        self,
        ruin_threshold: float = DEFAULT_RUIN_THRESHOLD,
        seed: int | None = None,
    ) -> None:
        """
        Initialize the Monte Carlo analyzer.
        
        Args:
            ruin_threshold: Drawdown level that defines ruin (negative, e.g., -0.50).
                           Default is -50% (-0.50).
            seed: Random seed for reproducibility. None for random.
        """
        if ruin_threshold >= 0:
            raise ValueError("ruin_threshold must be negative (e.g., -0.50 for -50%)")
        
        self._ruin_threshold = ruin_threshold
        self._seed = seed
        
        if seed is not None:
            random.seed(seed)
        
        logger.debug(
            f"MonteCarloAnalyzer initialized with ruin_threshold={ruin_threshold:.2%}"
        )
    
    @property
    def ruin_threshold(self) -> float:
        """Get the ruin threshold."""
        return self._ruin_threshold
    
    def _load_trade_returns(
        self,
        source: str | Path | list[float] | dict[str, Any],
    ) -> tuple[list[float], float]:
        """
        Load trade returns from various sources.
        
        Args:
            source: Path to backtest_results.json, list of returns, or dict.
        
        Returns:
            Tuple of (list of trade returns, initial capital).
        
        Raises:
            ValueError: If source format is invalid or no trades found.
        """
        initial_capital = 100000.0  # Default
        
        if isinstance(source, list):
            # Direct list of returns
            return source, initial_capital
        
        if isinstance(source, dict):
            # Dictionary format (backtest results)
            return self._extract_returns_from_dict(source)
        
        # File path
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Backtest results file not found: {path}")
        
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        
        return self._extract_returns_from_dict(data)
    
    def _extract_returns_from_dict(
        self,
        data: dict[str, Any],
    ) -> tuple[list[float], float]:
        """
        Extract trade returns from backtest results dictionary.
        
        Supports multiple formats:
        - BacktestResults format with 'trades' list
        - Simple list of returns under 'returns' key
        - Direct 'trade_returns' list
        
        Args:
            data: Backtest results dictionary.
        
        Returns:
            Tuple of (list of trade returns, initial capital).
        """
        initial_capital = data.get("initial_capital", 100000.0)
        
        # Try different formats
        if "trades" in data and isinstance(data["trades"], list):
            # BacktestResults format - extract P&L from each trade
            trades = data["trades"]
            returns = []
            
            for trade in trades:
                if isinstance(trade, dict):
                    # Try different P&L field names
                    pnl = trade.get("pnl") or trade.get("profit") or trade.get("return") or 0.0
                    if pnl != 0:
                        returns.append(float(pnl))
                elif isinstance(trade, (int, float)):
                    returns.append(float(trade))
            
            if not returns:
                # If no P&L in trades, try to calculate from price differences
                logger.warning("No P&L found in trades, using raw values if available")
                returns = [float(t.get("pnl", 0)) for t in trades if isinstance(t, dict)]
            
            return returns, initial_capital
        
        if "returns" in data:
            return [float(r) for r in data["returns"]], initial_capital
        
        if "trade_returns" in data:
            return [float(r) for r in data["trade_returns"]], initial_capital
        
        raise ValueError(
            "Could not find trade returns in data. "
            "Expected 'trades', 'returns', or 'trade_returns' key."
        )
    
    def _simulate_equity_curve(
        self,
        returns: list[float],
        initial_capital: float,
    ) -> tuple[float, float]:
        """
        Simulate equity curve and calculate max drawdown.
        
        Args:
            returns: List of trade returns (P&L values).
            initial_capital: Starting capital.
        
        Returns:
            Tuple of (max_drawdown_percentage, final_equity_change_percentage).
        """
        equity = initial_capital
        peak = initial_capital
        max_drawdown = 0.0
        
        for pnl in returns:
            equity += pnl
            
            if equity > peak:
                peak = equity
            
            if peak > 0:
                drawdown = (equity - peak) / peak
                if drawdown < max_drawdown:
                    max_drawdown = drawdown
        
        final_change = (equity - initial_capital) / initial_capital if initial_capital > 0 else 0.0
        
        return max_drawdown, final_change
    
    def analyze(
        self,
        source: str | Path | list[float] | dict[str, Any],
        simulations: int = DEFAULT_SIMULATIONS,
        store_details: bool = False,
    ) -> MonteCarloResults:
        """
        Run Monte Carlo simulation to estimate Risk of Ruin.
        
        Args:
            source: Trade data source - can be:
                   - Path to backtest_results.json
                   - List of trade returns (P&L values)
                   - Dictionary with backtest results
            simulations: Number of Monte Carlo simulations to run.
            store_details: If True, store per-simulation statistics.
        
        Returns:
            MonteCarloResults with risk metrics.
        
        Raises:
            ValueError: If no valid trade data found.
            FileNotFoundError: If source file doesn't exist.
        """
        # Load trade returns
        returns, initial_capital = self._load_trade_returns(source)
        
        if not returns:
            raise ValueError("No trade returns found in source data")
        
        # Calculate original sequence stats
        original_max_dd, original_return = self._simulate_equity_curve(returns, initial_capital)
        
        logger.info(
            f"Running Monte Carlo analysis: {simulations} simulations, "
            f"{len(returns)} trades, ruin threshold: {self._ruin_threshold:.1%}"
        )
        
        # Run simulations
        max_drawdowns: list[float] = []
        final_equities: list[float] = []
        ruin_count = 0
        simulation_details: list[dict[str, float]] = []
        
        for i in range(simulations):
            # Shuffle trade order
            shuffled = returns.copy()
            random.shuffle(shuffled)
            
            # Simulate equity curve
            max_dd, final_change = self._simulate_equity_curve(shuffled, initial_capital)
            
            max_drawdowns.append(max_dd)
            final_equities.append(final_change)
            
            # Check for ruin
            if max_dd <= self._ruin_threshold:
                ruin_count += 1
            
            if store_details:
                simulation_details.append({
                    "simulation": i + 1,
                    "max_drawdown": max_dd,
                    "final_equity_pct": final_change,
                    "hit_ruin": max_dd <= self._ruin_threshold,
                })
            
            # Progress logging for large simulations
            if (i + 1) % 500 == 0:
                logger.debug(f"Completed {i + 1}/{simulations} simulations")
        
        # Calculate statistics
        max_drawdowns_sorted = sorted(max_drawdowns)
        final_equities_sorted = sorted(final_equities)
        
        n = len(max_drawdowns)
        
        # Percentile indices
        p5_idx = int(n * 0.05)
        p50_idx = int(n * 0.50)
        p95_idx = int(n * 0.95)
        
        results = MonteCarloResults(
            simulations=simulations,
            ruin_threshold=self._ruin_threshold,
            risk_of_ruin=ruin_count / simulations,
            ruin_count=ruin_count,
            median_max_drawdown=max_drawdowns_sorted[p50_idx],
            avg_max_drawdown=sum(max_drawdowns) / n,
            worst_drawdown=min(max_drawdowns),
            percentile_5_drawdown=max_drawdowns_sorted[p5_idx],
            percentile_95_drawdown=max_drawdowns_sorted[p95_idx],
            best_final_equity_pct=max(final_equities),
            worst_final_equity_pct=min(final_equities),
            median_final_equity_pct=final_equities_sorted[p50_idx],
            original_trade_count=len(returns),
            original_total_return=original_return,
            simulation_details=simulation_details if store_details else [],
        )
        
        logger.success(
            f"Monte Carlo analysis complete: "
            f"Risk of Ruin = {results.risk_of_ruin:.2%} "
            f"({ruin_count}/{simulations} simulations hit {self._ruin_threshold:.0%})"
        )
        
        return results
    
    def analyze_with_confidence(
        self,
        source: str | Path | list[float] | dict[str, Any],
        simulations: int = DEFAULT_SIMULATIONS,
        confidence_levels: list[float] | None = None,
    ) -> dict[str, Any]:
        """
        Run Monte Carlo analysis with multiple confidence level outputs.
        
        Args:
            source: Trade data source.
            simulations: Number of simulations.
            confidence_levels: List of confidence levels (e.g., [0.90, 0.95, 0.99]).
        
        Returns:
            Dictionary with results and confidence intervals.
        """
        if confidence_levels is None:
            confidence_levels = [0.90, 0.95, 0.99]
        
        results = self.analyze(source, simulations, store_details=True)
        
        # Calculate confidence intervals for max drawdown
        max_drawdowns = sorted([d["max_drawdown"] for d in results.simulation_details])
        n = len(max_drawdowns)
        
        confidence_intervals = {}
        for level in confidence_levels:
            idx = int(n * (1 - level))
            confidence_intervals[f"drawdown_at_{int(level*100)}pct"] = max_drawdowns[idx]
        
        return {
            "results": results,
            "confidence_intervals": confidence_intervals,
        }


def run_monte_carlo_analysis(
    backtest_path: str | Path = "backtest_results.json",
    simulations: int = 1000,
    ruin_threshold: float = -0.50,
    output_path: str | Path | None = None,
) -> MonteCarloResults:
    """
    Convenience function to run Monte Carlo analysis.
    
    Args:
        backtest_path: Path to backtest results JSON file.
        simulations: Number of Monte Carlo simulations.
        ruin_threshold: Drawdown threshold for ruin (e.g., -0.50 for -50%).
        output_path: Optional path to save results.
    
    Returns:
        MonteCarloResults with analysis results.
    
    Example:
        >>> results = run_monte_carlo_analysis(
        ...     "backtest_results.json",
        ...     simulations=1000,
        ...     ruin_threshold=-0.50,
        ... )
        >>> print(f"Risk of Ruin: {results.risk_of_ruin:.2%}")
    """
    analyzer = MonteCarloAnalyzer(ruin_threshold=ruin_threshold)
    results = analyzer.analyze(backtest_path, simulations=simulations)
    
    if output_path:
        results.save(output_path)
    
    return results


# CLI entry point
def main() -> None:
    """Command-line interface for Monte Carlo analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Monte Carlo Risk of Ruin Analysis",
    )
    parser.add_argument(
        "backtest_file",
        type=str,
        help="Path to backtest_results.json file",
    )
    parser.add_argument(
        "--simulations",
        "-n",
        type=int,
        default=1000,
        help="Number of Monte Carlo simulations (default: 1000)",
    )
    parser.add_argument(
        "--ruin-threshold",
        "-r",
        type=float,
        default=-0.50,
        help="Ruin threshold as decimal (default: -0.50 for -50%%)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output path for results JSON",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    
    args = parser.parse_args()
    
    if args.seed is not None:
        random.seed(args.seed)
    
    results = run_monte_carlo_analysis(
        backtest_path=args.backtest_file,
        simulations=args.simulations,
        ruin_threshold=args.ruin_threshold,
        output_path=args.output,
    )
    
    # Print summary
    print("\n" + "=" * 60)
    print("MONTE CARLO RISK OF RUIN ANALYSIS")
    print("=" * 60)
    print(f"Simulations:           {results.simulations:,}")
    print(f"Trade Count:           {results.original_trade_count}")
    print(f"Ruin Threshold:        {results.ruin_threshold:.1%}")
    print("-" * 60)
    print(f"RISK OF RUIN:          {results.risk_of_ruin:.2%} ({results.ruin_count:,} hits)")
    print("-" * 60)
    print(f"Median Max Drawdown:   {results.median_max_drawdown:.2%}")
    print(f"Average Max Drawdown:  {results.avg_max_drawdown:.2%}")
    print(f"Worst Drawdown:        {results.worst_drawdown:.2%}")
    print(f"5th Percentile DD:     {results.percentile_5_drawdown:.2%}")
    print(f"95th Percentile DD:    {results.percentile_95_drawdown:.2%}")
    print("-" * 60)
    print(f"Best Final Equity:     {results.best_final_equity_pct:+.2%}")
    print(f"Median Final Equity:   {results.median_final_equity_pct:+.2%}")
    print(f"Worst Final Equity:    {results.worst_final_equity_pct:+.2%}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

