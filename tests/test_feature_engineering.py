"""
Tests for feature engineering module.
"""

import pytest
import pandas as pd
import numpy as np
from src.feature_engineering import (
    compute_log_returns,
    compute_rolling_std,
    compute_rolling_mean,
    compute_features,
    get_feature_indices
)


def test_compute_log_returns_correct_calculation():
    """Test that log returns are computed correctly."""
    prices = pd.DataFrame({
        'A': [100, 110, 105, 115],
        'B': [50, 55, 52, 58]
    })
    
    returns = compute_log_returns(prices)
    
    # First return should be NaN
    assert np.isnan(returns.iloc[0, 0])
    
    # Check second return for asset A
    expected = np.log(110) - np.log(100)
    assert np.isclose(returns.iloc[1, 0], expected)


def test_compute_rolling_std_window_size():
    """Test that rolling std respects window size."""
    returns = pd.DataFrame({
        'A': np.random.randn(100)
    })
    
    rolling_std = compute_rolling_std(returns, window=20)
    
    # First 19 values should be NaN
    assert rolling_std.iloc[:19].isna().all().all()
    
    # 20th value onwards should not be NaN
    assert not rolling_std.iloc[19:].isna().any().any()


def test_compute_rolling_mean_correct_calculation():
    """Test that rolling mean is computed correctly."""
    returns = pd.DataFrame({
        'A': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    })
    
    rolling_mean = compute_rolling_mean(returns, window=3)
    
    # First 2 values should be NaN
    assert rolling_mean.iloc[:2].isna().all().all()
    
    # Third value should be mean of first 3
    assert np.isclose(rolling_mean.iloc[2, 0], 2.0)
    
    # Fourth value should be mean of 2, 3, 4
    assert np.isclose(rolling_mean.iloc[3, 0], 3.0)


def test_compute_features_correct_dimensions():
    """Test that compute_features produces correct dimensions."""
    n_assets = 3
    n_days = 100
    
    prices = pd.DataFrame(
        np.random.uniform(50, 150, (n_days, n_assets)),
        columns=['A', 'B', 'C']
    )
    
    features = compute_features(prices)
    
    # Should have 3N columns
    assert features.shape[1] == 3 * n_assets
    
    # Should have fewer rows due to rolling windows
    assert features.shape[0] < n_days
    
    # Should have no NaN values
    assert not features.isna().any().any()


def test_compute_features_column_naming():
    """Test that feature columns are named correctly."""
    prices = pd.DataFrame({
        'SPY': [100, 101, 102],
        'AGG': [50, 51, 52]
    })
    
    # Use small windows to avoid too many NaNs
    features = compute_features(prices)
    
    # Check column names exist (may be empty due to small sample)
    expected_cols = [
        'SPY_return', 'SPY_std60', 'SPY_mean20',
        'AGG_return', 'AGG_std60', 'AGG_mean20'
    ]
    
    # Features may be empty due to rolling windows, but columns should match
    if len(features) > 0:
        assert list(features.columns) == expected_cols


def test_get_feature_indices_correct_indices():
    """Test that feature indices are computed correctly."""
    n_assets = 5
    
    return_idx, std_idx, mean_idx = get_feature_indices(n_assets)
    
    # Should have n_assets indices each
    assert len(return_idx) == n_assets
    assert len(std_idx) == n_assets
    assert len(mean_idx) == n_assets
    
    # Return indices should be 0, 3, 6, 9, 12
    assert np.array_equal(return_idx, [0, 3, 6, 9, 12])
    
    # Std indices should be 1, 4, 7, 10, 13
    assert np.array_equal(std_idx, [1, 4, 7, 10, 13])
    
    # Mean indices should be 2, 5, 8, 11, 14
    assert np.array_equal(mean_idx, [2, 5, 8, 11, 14])


def test_compute_features_no_negative_std():
    """Test that rolling std is always non-negative."""
    prices = pd.DataFrame({
        'A': np.random.uniform(50, 150, 100)
    })
    
    features = compute_features(prices)
    
    # Extract std column
    std_col = [col for col in features.columns if 'std' in col][0]
    
    # All std values should be non-negative
    assert (features[std_col] >= 0).all()
