"""
Tests for MVO optimizer module.
"""

import pytest
import numpy as np
from src.mvo_optimizer import (
    optimize_portfolio,
    MVOOptimizer,
    compute_turnover,
    compute_effective_n_positions
)


def test_optimize_portfolio_fully_invested():
    """Test that optimized portfolio is fully invested."""
    np.random.seed(42)
    n_assets = 5
    
    expected_returns = np.random.randn(n_assets) * 0.01
    expected_covariance = np.eye(n_assets) * 0.01
    previous_weights = np.ones(n_assets) / n_assets
    
    weights = optimize_portfolio(
        expected_returns,
        expected_covariance,
        previous_weights
    )
    
    # Should sum to 1
    assert np.isclose(weights.sum(), 1.0)


def test_optimize_portfolio_long_only():
    """Test that optimized portfolio is long-only."""
    np.random.seed(42)
    n_assets = 5
    
    expected_returns = np.random.randn(n_assets) * 0.01
    expected_covariance = np.eye(n_assets) * 0.01
    previous_weights = np.ones(n_assets) / n_assets
    
    weights = optimize_portfolio(
        expected_returns,
        expected_covariance,
        previous_weights
    )
    
    # All weights should be non-negative
    assert (weights >= 0).all()


def test_optimize_portfolio_max_weight_constraint():
    """Test that max weight constraint is respected."""
    np.random.seed(42)
    n_assets = 5
    w_max = 0.3
    
    # Create scenario where one asset is very attractive
    expected_returns = np.array([0.1, 0.01, 0.01, 0.01, 0.01])
    expected_covariance = np.eye(n_assets) * 0.01
    previous_weights = np.ones(n_assets) / n_assets
    
    weights = optimize_portfolio(
        expected_returns,
        expected_covariance,
        previous_weights,
        w_max=w_max
    )
    
    # No weight should exceed w_max
    assert (weights <= w_max + 1e-6).all()


def test_optimize_portfolio_transaction_cost_penalty():
    """Test that transaction cost penalty reduces turnover."""
    np.random.seed(42)
    n_assets = 3
    
    expected_returns = np.array([0.01, 0.01, 0.01])
    expected_covariance = np.eye(n_assets) * 0.01
    previous_weights = np.array([0.5, 0.3, 0.2])
    
    # Optimize with high transaction cost
    weights_high_tau = optimize_portfolio(
        expected_returns,
        expected_covariance,
        previous_weights,
        tau=0.1
    )
    
    # Optimize with low transaction cost
    weights_low_tau = optimize_portfolio(
        expected_returns,
        expected_covariance,
        previous_weights,
        tau=0.001
    )
    
    # High tau should result in weights closer to previous
    turnover_high = compute_turnover(weights_high_tau, previous_weights)
    turnover_low = compute_turnover(weights_low_tau, previous_weights)
    
    assert turnover_high <= turnover_low + 1e-6


def test_mvo_optimizer_initialization():
    """Test MVOOptimizer initialization."""
    optimizer = MVOOptimizer(n_assets=5, gamma=1.0, tau=0.001, w_max=0.5)
    
    assert optimizer.n_assets == 5
    assert optimizer.gamma == 1.0
    assert optimizer.tau == 0.001
    assert optimizer.w_max == 0.5
    
    # Should initialize with equal weights
    weights = optimizer.get_current_weights()
    assert np.allclose(weights, 0.2)


def test_mvo_optimizer_optimize():
    """Test MVOOptimizer optimize method."""
    np.random.seed(42)
    optimizer = MVOOptimizer(n_assets=4)
    
    expected_returns = np.random.randn(4) * 0.01
    expected_covariance = np.eye(4) * 0.01
    
    weights = optimizer.optimize(expected_returns, expected_covariance)
    
    # Should return valid weights
    assert len(weights) == 4
    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= 0).all()


def test_compute_turnover_zero_for_same_weights():
    """Test that turnover is zero when weights don't change."""
    weights = np.array([0.2, 0.3, 0.5])
    
    turnover = compute_turnover(weights, weights)
    
    assert np.isclose(turnover, 0.0)


def test_compute_turnover_correct_calculation():
    """Test turnover calculation."""
    current = np.array([0.4, 0.3, 0.3])
    previous = np.array([0.2, 0.5, 0.3])
    
    # Turnover = 0.5 * (|0.4-0.2| + |0.3-0.5| + |0.3-0.3|)
    #          = 0.5 * (0.2 + 0.2 + 0.0) = 0.2
    turnover = compute_turnover(current, previous)
    
    assert np.isclose(turnover, 0.2)


def test_compute_effective_n_positions_equal_weights():
    """Test that equal weights give N_eff = N."""
    n_assets = 5
    weights = np.ones(n_assets) / n_assets
    
    n_eff = compute_effective_n_positions(weights)
    
    assert np.isclose(n_eff, n_assets)


def test_compute_effective_n_positions_single_position():
    """Test that single position gives N_eff = 1."""
    weights = np.array([1.0, 0.0, 0.0, 0.0])
    
    n_eff = compute_effective_n_positions(weights)
    
    assert np.isclose(n_eff, 1.0)


def test_compute_effective_n_positions_range():
    """Test that N_eff is between 1 and N."""
    np.random.seed(42)
    
    for _ in range(10):
        n_assets = 5
        weights = np.random.rand(n_assets)
        weights = weights / weights.sum()
        
        n_eff = compute_effective_n_positions(weights)
        
        assert 1.0 <= n_eff <= n_assets
