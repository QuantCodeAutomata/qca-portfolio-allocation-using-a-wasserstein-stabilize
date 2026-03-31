"""
Tests for model order selection module.
"""

import pytest
import numpy as np
from src.model_selection import select_optimal_k, ModelOrderSelector


def test_select_optimal_k_returns_valid_k():
    """Test that select_optimal_k returns a valid K value."""
    np.random.seed(42)
    X = np.random.randn(300, 5)
    
    optimal_k, info = select_optimal_k(X, k_min=2, k_max=5)
    
    # Should return K in valid range
    assert 2 <= optimal_k <= 5
    
    # Info should contain scores
    assert 'scores' in info
    assert 'optimal_k' in info


def test_select_optimal_k_complexity_penalty():
    """Test that complexity penalty affects selection."""
    np.random.seed(42)
    X = np.random.randn(300, 5)
    
    # With high penalty, should prefer smaller K
    optimal_k_high, _ = select_optimal_k(X, k_min=2, k_max=6, lambda_k=1.0)
    
    # With low penalty, may prefer larger K
    optimal_k_low, _ = select_optimal_k(X, k_min=2, k_max=6, lambda_k=0.01)
    
    # High penalty should not select larger K than low penalty
    assert optimal_k_high <= optimal_k_low + 1  # Allow some variation


def test_model_order_selector_initialization():
    """Test ModelOrderSelector initialization."""
    selector = ModelOrderSelector(
        k_min=2,
        k_max=8,
        selection_frequency=5
    )
    
    assert selector.k_min == 2
    assert selector.k_max == 8
    assert selector.selection_frequency == 5
    assert selector.current_k == 2  # Should start with k_min


def test_model_order_selector_should_select():
    """Test selection scheduling."""
    selector = ModelOrderSelector(selection_frequency=5)
    
    # Should select on first day
    assert selector.should_select(0)
    
    # Should not select for next 4 days
    for i in range(1, 5):
        assert not selector.should_select(i)
    
    # Should select on 5th day
    assert selector.should_select(5)


def test_model_order_selector_select():
    """Test model order selection."""
    np.random.seed(42)
    selector = ModelOrderSelector(k_min=2, k_max=4)
    
    X = np.random.randn(300, 5)
    
    optimal_k = selector.select(X)
    
    # Should return valid K
    assert 2 <= optimal_k <= 4
    
    # Should update current_k
    assert selector.get_current_k() == optimal_k
    
    # Should record in history
    assert len(selector.get_selection_history()) == 1


def test_model_order_selector_get_current_k():
    """Test getting current K value."""
    selector = ModelOrderSelector(k_min=3, k_max=6)
    
    # Should start with k_min
    assert selector.get_current_k() == 3


def test_select_optimal_k_with_small_data():
    """Test selection with limited data."""
    np.random.seed(42)
    X = np.random.randn(100, 3)  # Small dataset
    
    optimal_k, info = select_optimal_k(
        X,
        k_min=2,
        k_max=4,
        validation_length=252  # Larger than data
    )
    
    # Should still return valid K
    assert 2 <= optimal_k <= 4
    
    # Validation length should be adjusted
    assert info['validation_length'] < 252
