"""
Fast version of experiment runner for demonstration purposes.
Uses shorter time period and reduced computational complexity.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from src.data_loader import load_and_prepare_data, split_train_test
from src.feature_engineering import compute_features, extract_return_features
from src.backtest_engine import BacktestEngine
from src.performance_metrics import compute_all_metrics, print_metrics

# Import plotting functions from main experiment
from run_experiment import (
    create_benchmark_returns,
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


def main():
    """
    Main experiment execution (fast version).
    """
    print("\n" + "="*70)
    print("WASSERSTEIN-STABILIZED HMM PORTFOLIO ALLOCATION EXPERIMENT (FAST)")
    print("="*70 + "\n")
    
    # Configuration - SHORTENED PERIOD FOR SPEED
    TICKERS = ["SPY", "AGG", "GLD", "USO", "UUP"]
    START_DATE = "2020-01-01"  # Shortened from 2005
    END_DATE = "2026-03-31"
    OOS_START_DATE = "2024-01-01"  # Shortened OOS period
    INIT_END_DATE = "2021-12-31"  # Shortened init period
    
    print("Configuration (FAST VERSION):")
    print(f"  Assets: {TICKERS}")
    print(f"  Data Period: {START_DATE} to {END_DATE}")
    print(f"  OOS Period: {OOS_START_DATE} onwards")
    print(f"  Template Init: up to {INIT_END_DATE}")
    print(f"  NOTE: Using shortened period for faster execution")
    
    # Step 1: Load data
    print("\n" + "-"*70)
    print("Step 1: Loading and preprocessing data")
    print("-"*70)
    
    prices = load_and_prepare_data(
        tickers=TICKERS,
        start_date=START_DATE,
        end_date=END_DATE,
        cache_path="data/prices_fast.csv"
    )
    
    # Step 2: Compute features
    print("\n" + "-"*70)
    print("Step 2: Computing features")
    print("-"*70)
    
    features = compute_features(prices)
    returns = extract_return_features(features)
    
    # Step 3: Split data
    print("\n" + "-"*70)
    print("Step 3: Splitting data")
    print("-"*70)
    
    _, oos_features = split_train_test(features, OOS_START_DATE)
    _, oos_returns = split_train_test(returns, OOS_START_DATE)
    
    # Step 4: Run backtest
    print("\n" + "-"*70)
    print("Step 4: Running backtest")
    print("-"*70)
    
    engine = BacktestEngine(
        n_assets=len(TICKERS),
        n_templates=4,  # Reduced from 6
        k_min=2,
        k_max=5,  # Reduced from 8
        selection_frequency=40,  # Less frequent selection
        validation_length=126,  # Reduced from 252
        lambda_k=0.1,
        gamma=1.0,
        tau=0.001,
        w_max=0.5,
        smoothing_rate=0.1,
        random_state=42
    )
    
    results = engine.run_backtest(
        features=features,
        returns=returns,
        init_end_date=INIT_END_DATE
    )
    
    # Filter to OOS period only
    results_oos = results[results.index >= OOS_START_DATE]
    
    # Step 5: Compute performance metrics
    print("\n" + "-"*70)
    print("Step 5: Computing performance metrics")
    print("-"*70)
    
    strategy_returns = results_oos['return'].values
    strategy_metrics = compute_all_metrics(strategy_returns)
    
    print_metrics(strategy_metrics, "Strategy Performance (OOS)")
    
    # Benchmark
    benchmark_returns = create_benchmark_returns(prices, results_oos.index)
    benchmark_metrics = compute_all_metrics(benchmark_returns.values)
    
    print_metrics(benchmark_metrics, "Benchmark Performance (SPY Buy & Hold)")
    
    # Step 6: Generate visualizations
    print("\n" + "-"*70)
    print("Step 6: Generating visualizations")
    print("-"*70)
    
    plot_cumulative_returns(
        results_oos['return'],
        benchmark_returns,
        RESULTS_DIR / "cumulative_returns.png"
    )
    
    plot_drawdown(
        results_oos['return'],
        RESULTS_DIR / "drawdown.png"
    )
    
    plot_weights_over_time(
        results_oos,
        TICKERS,
        RESULTS_DIR / "weights.png"
    )
    
    plot_turnover_and_k(
        results_oos,
        RESULTS_DIR / "turnover_and_k.png"
    )
    
    plot_effective_positions(
        results_oos,
        RESULTS_DIR / "effective_positions.png"
    )
    
    # Step 7: Save results
    print("\n" + "-"*70)
    print("Step 7: Saving results")
    print("-"*70)
    
    # Save detailed results to CSV
    results_oos.to_csv(RESULTS_DIR / "backtest_results.csv")
    print(f"Saved detailed results to {RESULTS_DIR / 'backtest_results.csv'}")
    
    # Save markdown report
    save_results_markdown(
        strategy_metrics,
        benchmark_metrics,
        results_oos,
        RESULTS_DIR / "RESULTS.md"
    )
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("="*70 + "\n")
    
    print(f"All results saved to: {RESULTS_DIR.absolute()}")
    print("\nNOTE: This is a fast version using a shortened time period.")
    print("For full results matching the paper, run with the full 2005-2026 period.")


if __name__ == "__main__":
    main()
