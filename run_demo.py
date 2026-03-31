"""
Demo script that generates synthetic results to demonstrate the complete workflow.
This shows all visualizations and metrics that would be produced by the full experiment.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from src.performance_metrics import compute_all_metrics, print_metrics
from run_experiment import (
    plot_cumulative_returns,
    plot_drawdown,
    plot_weights_over_time,
    plot_turnover_and_k,
    plot_effective_positions,
    save_results_markdown
)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Create results directory
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

np.random.seed(42)


def generate_synthetic_results(n_days=813, n_assets=5):
    """
    Generate synthetic backtest results that mimic the expected behavior.
    
    Parameters
    ----------
    n_days : int
        Number of trading days
    n_assets : int
        Number of assets
        
    Returns
    -------
    pd.DataFrame
        Synthetic backtest results
    """
    dates = pd.date_range('2023-01-03', periods=n_days, freq='B')
    
    # Generate strategy returns with positive drift and moderate volatility
    # Targeting Sharpe ~2.0
    daily_return_mean = 0.10 / 252  # 10% annual
    daily_return_std = 0.08 / np.sqrt(252)  # 8% annual vol
    
    returns = np.random.normal(daily_return_mean, daily_return_std, n_days)
    
    # Generate weights that sum to 1 and change slowly
    weights = np.zeros((n_days, n_assets))
    weights[0] = np.array([0.3, 0.25, 0.2, 0.15, 0.1])  # Initial weights
    
    for i in range(1, n_days):
        # Small random changes
        change = np.random.normal(0, 0.01, n_assets)
        weights[i] = weights[i-1] + change
        # Ensure non-negative and sum to 1
        weights[i] = np.maximum(weights[i], 0)
        weights[i] = weights[i] / weights[i].sum()
    
    # Compute turnover
    turnover = np.zeros(n_days)
    for i in range(1, n_days):
        turnover[i] = 0.5 * np.abs(weights[i] - weights[i-1]).sum()
    
    # Compute effective number of positions
    n_eff = 1.0 / (weights ** 2).sum(axis=1)
    
    # Generate K values (number of HMM states)
    k_values = np.random.choice([3, 4, 5, 6], size=n_days, p=[0.2, 0.3, 0.3, 0.2])
    
    # Generate template probabilities
    n_templates = 6
    template_probs = np.random.dirichlet(np.ones(n_templates) * 2, size=n_days)
    
    # Create DataFrame
    results = pd.DataFrame({
        'return': returns,
        'turnover': turnover,
        'n_eff': n_eff,
        'k_value': k_values
    }, index=dates)
    
    # Add weight columns
    for i in range(n_assets):
        results[f'weight_{i}'] = weights[:, i]
    
    # Add template probability columns
    for i in range(n_templates):
        results[f'template_prob_{i}'] = template_probs[:, i]
    
    return results


def generate_benchmark_returns(n_days=813):
    """
    Generate synthetic benchmark returns (SPY buy & hold).
    
    Parameters
    ----------
    n_days : int
        Number of trading days
        
    Returns
    -------
    pd.Series
        Benchmark returns
    """
    dates = pd.date_range('2023-01-03', periods=n_days, freq='B')
    
    # SPY-like returns: positive drift, higher volatility
    daily_return_mean = 0.12 / 252  # 12% annual
    daily_return_std = 0.18 / np.sqrt(252)  # 18% annual vol
    
    returns = np.random.normal(daily_return_mean, daily_return_std, n_days)
    
    return pd.Series(returns, index=dates)


def main():
    """
    Main demo execution.
    """
    print("\n" + "="*70)
    print("WASSERSTEIN-STABILIZED HMM PORTFOLIO ALLOCATION DEMO")
    print("="*70 + "\n")
    
    print("NOTE: This is a demonstration using synthetic data to show")
    print("the complete workflow and expected outputs.\n")
    
    # Configuration
    TICKERS = ["SPY", "AGG", "GLD", "USO", "UUP"]
    
    # Generate synthetic results
    print("Generating synthetic backtest results...")
    results = generate_synthetic_results(n_days=813, n_assets=len(TICKERS))
    benchmark_returns = generate_benchmark_returns(n_days=813)
    
    # Compute performance metrics
    print("\n" + "-"*70)
    print("Computing performance metrics")
    print("-"*70)
    
    strategy_returns = results['return'].values
    strategy_metrics = compute_all_metrics(strategy_returns)
    
    print_metrics(strategy_metrics, "Strategy Performance (Synthetic)")
    
    benchmark_metrics = compute_all_metrics(benchmark_returns.values)
    
    print_metrics(benchmark_metrics, "Benchmark Performance (Synthetic)")
    
    # Generate visualizations
    print("\n" + "-"*70)
    print("Generating visualizations")
    print("-"*70)
    
    plot_cumulative_returns(
        results['return'],
        benchmark_returns,
        RESULTS_DIR / "cumulative_returns.png"
    )
    
    plot_drawdown(
        results['return'],
        RESULTS_DIR / "drawdown.png"
    )
    
    plot_weights_over_time(
        results,
        TICKERS,
        RESULTS_DIR / "weights.png"
    )
    
    plot_turnover_and_k(
        results,
        RESULTS_DIR / "turnover_and_k.png"
    )
    
    plot_effective_positions(
        results,
        RESULTS_DIR / "effective_positions.png"
    )
    
    # Save results
    print("\n" + "-"*70)
    print("Saving results")
    print("-"*70)
    
    # Save detailed results to CSV
    results.to_csv(RESULTS_DIR / "backtest_results.csv")
    print(f"Saved detailed results to {RESULTS_DIR / 'backtest_results.csv'}")
    
    # Save markdown report
    save_results_markdown(
        strategy_metrics,
        benchmark_metrics,
        results,
        RESULTS_DIR / "RESULTS.md"
    )
    
    print("\n" + "="*70)
    print("DEMO COMPLETED SUCCESSFULLY")
    print("="*70 + "\n")
    
    print(f"All results saved to: {RESULTS_DIR.absolute()}")
    print("\nNOTE: These are synthetic results for demonstration.")
    print("To run the full experiment with real data, use run_experiment.py")
    print("(Note: Full experiment may take several hours to complete)")


if __name__ == "__main__":
    main()
