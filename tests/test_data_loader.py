"""
Tests for data loading and preprocessing module.
"""

import pytest
import pandas as pd
import numpy as np
from src.data_loader import preprocess_data, split_train_test


def test_preprocess_data_removes_missing_values():
    """Test that preprocess_data removes rows with missing values."""
    # Create sample data with missing values
    dates = pd.date_range('2020-01-01', periods=10)
    data = pd.DataFrame({
        'A': [1, 2, np.nan, 4, 5, 6, 7, 8, 9, 10],
        'B': [10, 20, 30, 40, np.nan, 60, 70, 80, 90, 100]
    }, index=dates)
    
    # Preprocess
    clean_data = preprocess_data(data)
    
    # Should have no missing values
    assert clean_data.isna().sum().sum() == 0
    
    # Should have removed 2 rows
    assert len(clean_data) == 8


def test_preprocess_data_validates_positive_prices():
    """Test that preprocess_data validates positive prices."""
    dates = pd.date_range('2020-01-01', periods=5)
    data = pd.DataFrame({
        'A': [1, 2, -1, 4, 5],
        'B': [10, 20, 30, 40, 50]
    }, index=dates)
    
    # Should raise assertion error for negative prices
    with pytest.raises(AssertionError):
        preprocess_data(data)


def test_split_train_test_correct_split():
    """Test that split_train_test correctly splits data."""
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
    data = pd.DataFrame({
        'A': np.random.randn(len(dates)),
        'B': np.random.randn(len(dates))
    }, index=dates)
    
    # Split at 2023-01-01
    train, test = split_train_test(data, oos_start_date='2023-01-01')
    
    # Check split is correct
    assert train.index[-1] < pd.Timestamp('2023-01-01')
    assert test.index[0] >= pd.Timestamp('2023-01-01')
    
    # Check no overlap
    assert len(set(train.index) & set(test.index)) == 0
    
    # Check all data is included
    assert len(train) + len(test) == len(data)


def test_split_train_test_empty_test_set():
    """Test split_train_test when OOS date is after data end."""
    dates = pd.date_range('2020-01-01', '2020-12-31', freq='D')
    data = pd.DataFrame({
        'A': np.random.randn(len(dates))
    }, index=dates)
    
    train, test = split_train_test(data, oos_start_date='2025-01-01')
    
    # All data should be in train
    assert len(train) == len(data)
    assert len(test) == 0
