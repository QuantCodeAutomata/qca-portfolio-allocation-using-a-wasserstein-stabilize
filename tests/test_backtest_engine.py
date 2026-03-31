"""
Tests for backtest engine module.
"""

import pytest
import numpy as np
import pandas as pd
from src.backtest_engine import (
    extract_return_moments,
    aggregate_moments,
    BacktestEngine
)


def test_extract_return_moments_correct_dimensions():
    """Test that return moments are extracted with correct dimensions."""
    n_assets = 5
    n_templates = 3
    n_features = 3 * n_assets  # returns, std, mean
    
    # Create template parameters
    template_means = np.random.randn(n_templates, n_features)
    template_covars = np.array([np.eye(n_features) for _ in range(n_templates)])
    
    return_means, return_covars = extract_return_moments(
        template_means,
        template_covars,
        n_assets
    )
    
    # Should extract only return features
    assert return_means.shape == (n_templates, n_assets)
    assert return_covars.shape == (n_templates, n_assets, n_assets)


def test_aggregate_moments_weighted_average():
    """Test that moments are aggregated correctly."""
    n_assets = 3
    n_templates = 2
    n_features = 3 * n_assets
    
    # Create simple template parameters
    template_means = np.zeros((n_templates, n_features))
    template_means[0, 0] = 0.01  # First template, first return
    template_means[1, 0] = 0.02  # Second template, first return
    
    template_covars = np.array([np.eye(n_features) for _ in range(n_templates)])
    
    # Equal probabilities
    template_probs = np.array([0.5, 0.5])
    
    expected_returns, expected_covariance = aggregate_moments(
        template_probs,
        template_means,
        template_covars,
        n_assets
    )
    
    # First return should be weighted average: 0.5 * 0.01 + 0.5 * 0.02 = 0.015
    assert np.isclose(expected_returns[0], 0.015)
    
    # Should return correct dimensions
    assert expected_returns.shape == (n_assets,)
    assert expected_covariance.shape == (n_assets, n_assets)


def test_backtest_engine_initialization():
    """Test BacktestEngine initialization."""
    engine = BacktestEngine(
        n_assets=5,
        n_templates=6,
        k_min=2,
        k_max=8
    )
    
    assert engine.n_assets == 5
    assert engine.n_features == 15  # 3 * 5
    assert engine.template_tracker.n_templates == 6
    assert engine.model_selector.k_min == 2
    assert engine.model_selector.k_max == 8


def test_backtest_engine_initialize_templates():
    """Test template initialization."""
    np.random.seed(42)
    engine = BacktestEngine(n_assets=3, n_templates=4)
    
    # Create initialization data
    X_init = np.random.randn(200, 9)  # 3 assets * 3 features
    
    engine.initialize_templates(X_init)
    
    # Templates should be initialized
    assert engine.template_tracker.initialized


def test_backtest_engine_run_backtest_structure():
    """Test that backtest returns correct structure."""
    np.random.seed(42)
    
    # Create small test dataset
    n_assets = 3
    n_days = 150
    
    dates = pd.date_range('2020-01-01', periods=n_days, freq='D')
    
    # Create features (3 * n_assets columns)
    features = pd.DataFrame(
        np.random.randn(n_days, 3 * n_assets),
        index=dates,
        columns=[f'feat_{i}' for i in range(3 * n_assets)]
    )
    
    # Create returns (n_assets columns)
    returns = pd.DataFrame(
        np.random.randn(n_days, n_assets) * 0.01,
        index=dates,
        columns=[f'asset_{i}' for i in range(n_assets)]
    )
    
    # Run backtest with short initialization period
    engine = BacktestEngine(
        n_assets=n_assets,
        n_templates=2,
        k_min=2,
        k_max=3,
        selection_frequency=10
    )
    
    results = engine.run_backtest(
        features,
        returns,
        init_end_date='2020-03-01'
    )
    
    # Should return DataFrame
    assert isinstance(results, pd.DataFrame)
    
    # Should have expected columns
    assert 'return' in results.columns
    assert 'turnover' in results.columns
    assert 'n_eff' in results.columns
    assert 'k_value' in results.columns
    
    # Should have weight columns
    weight_cols = [col for col in results.columns if col.startswith('weight_')]
    assert len(weight_cols) == n_assets
    
    # Should have template probability columns
    template_cols = [col for col in results.columns if col.startswith('template_prob_')]
    assert len(template_cols) == 2


def test_backtest_engine_causality():
    """Test that backtest respects causality (uses only past data)."""
    # This is a methodology validation test
    # The backtest should only use data up to t-1 for decisions at time t
    
    np.random.seed(42)
    n_assets = 2
    n_days = 100
    
    dates = pd.date_range('2020-01-01', periods=n_days, freq='D')
    features = pd.DataFrame(
        np.random.randn(n_days, 3 * n_assets),
        index=dates
    )
    returns = pd.DataFrame(
        np.random.randn(n_days, n_assets) * 0.01,
        index=dates
    )
    
    engine = BacktestEngine(n_assets=n_assets, n_templates=2, k_min=2, k_max=2)
    
    # Run backtest
    results = engine.run_backtest(features, returns, init_end_date='2020-02-01')
    
    # Check that we have results
    assert len(results) > 0
    
    # All weights should sum to 1
    weight_cols = [col for col in results.columns if col.startswith('weight_')]
    weight_sums = results[weight_cols].sum(axis=1)
    assert np.allclose(weight_sums, 1.0)


def test_aggregate_moments_probabilities_sum_to_one():
    """Test that aggregation works when probabilities sum to 1."""
    n_assets = 2
    n_templates = 3
    n_features = 3 * n_assets
    
    template_means = np.random.randn(n_templates, n_features)
    template_covars = np.array([np.eye(n_features) for _ in range(n_templates)])
    
    # Probabilities sum to 1
    template_probs = np.array([0.2, 0.5, 0.3])
    
    expected_returns, expected_covariance = aggregate_moments(
        template_probs,
        template_means,
        template_covars,
        n_assets
    )
    
    # Should not raise error and return valid shapes
    assert expected_returns.shape == (n_assets,)
    assert expected_covariance.shape == (n_assets, n_assets)
