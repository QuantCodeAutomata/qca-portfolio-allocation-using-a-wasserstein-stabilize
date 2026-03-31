"""
Mean-Variance Optimization module.

Implements transaction-cost-aware portfolio optimization with constraints:
- Fully invested (sum of weights = 1)
- Long-only (weights >= 0)
- Maximum position size constraint
"""

import numpy as np
import cvxpy as cp
from typing import Optional


def optimize_portfolio(
    expected_returns: np.ndarray,
    expected_covariance: np.ndarray,
    previous_weights: np.ndarray,
    gamma: float = 1.0,
    tau: float = 0.001,
    w_max: float = 0.5
) -> np.ndarray:
    """
    Solve mean-variance optimization with transaction costs.
    
    Objective:
    max_w  w^T * mu - gamma * w^T * Sigma * w - tau * ||w - w_prev||_1
    
    Subject to:
    - sum(w) = 1  (fully invested)
    - w >= 0      (long-only)
    - w <= w_max  (max position size)
    
    Parameters
    ----------
    expected_returns : np.ndarray
        Expected returns (N,)
    expected_covariance : np.ndarray
        Expected covariance matrix (N, N)
    previous_weights : np.ndarray
        Previous portfolio weights (N,)
    gamma : float
        Risk aversion parameter
    tau : float
        Transaction cost penalty
    w_max : float
        Maximum weight per asset
        
    Returns
    -------
    np.ndarray
        Optimal portfolio weights (N,)
    """
    n_assets = len(expected_returns)
    
    # Decision variable
    w = cp.Variable(n_assets)
    
    # Objective components
    return_term = expected_returns @ w
    risk_term = cp.quad_form(w, expected_covariance)
    turnover_term = cp.norm1(w - previous_weights)
    
    # Objective: maximize return - risk - transaction costs
    objective = cp.Maximize(return_term - gamma * risk_term - tau * turnover_term)
    
    # Constraints
    constraints = [
        cp.sum(w) == 1,           # Fully invested
        w >= 0,                    # Long-only
        w <= w_max                 # Max position size
    ]
    
    # Solve
    problem = cp.Problem(objective, constraints)
    
    try:
        problem.solve(solver=cp.ECOS)
        
        if problem.status not in ['optimal', 'optimal_inaccurate']:
            # If optimization fails, return previous weights
            print(f"Warning: Optimization failed with status {problem.status}, using previous weights")
            return previous_weights
        
        optimal_weights = w.value
        
        # Ensure weights sum to 1 (numerical precision)
        optimal_weights = optimal_weights / optimal_weights.sum()
        
        return optimal_weights
    
    except Exception as e:
        print(f"Warning: Optimization error: {e}, using previous weights")
        return previous_weights


class MVOOptimizer:
    """
    Mean-Variance Optimizer with transaction costs.
    """
    
    def __init__(
        self,
        n_assets: int,
        gamma: float = 1.0,
        tau: float = 0.001,
        w_max: float = 0.5
    ):
        """
        Initialize MVO optimizer.
        
        Parameters
        ----------
        n_assets : int
            Number of assets
        gamma : float
            Risk aversion parameter
        tau : float
            Transaction cost penalty
        w_max : float
            Maximum weight per asset
        """
        self.n_assets = n_assets
        self.gamma = gamma
        self.tau = tau
        self.w_max = w_max
        
        # Initialize with equal weights
        self.current_weights = np.ones(n_assets) / n_assets
    
    def optimize(
        self,
        expected_returns: np.ndarray,
        expected_covariance: np.ndarray
    ) -> np.ndarray:
        """
        Optimize portfolio weights.
        
        Parameters
        ----------
        expected_returns : np.ndarray
            Expected returns (N,)
        expected_covariance : np.ndarray
            Expected covariance matrix (N, N)
            
        Returns
        -------
        np.ndarray
            Optimal portfolio weights (N,)
        """
        # Add small regularization to covariance for numerical stability
        reg_covar = expected_covariance + 1e-6 * np.eye(self.n_assets)
        
        # Optimize
        new_weights = optimize_portfolio(
            expected_returns,
            reg_covar,
            self.current_weights,
            gamma=self.gamma,
            tau=self.tau,
            w_max=self.w_max
        )
        
        # Update current weights
        self.current_weights = new_weights
        
        return new_weights
    
    def get_current_weights(self) -> np.ndarray:
        """
        Get current portfolio weights.
        
        Returns
        -------
        np.ndarray
            Current weights (N,)
        """
        return self.current_weights.copy()
    
    def set_weights(self, weights: np.ndarray):
        """
        Set portfolio weights (e.g., for initialization).
        
        Parameters
        ----------
        weights : np.ndarray
            Weights to set (N,)
        """
        assert len(weights) == self.n_assets
        assert np.abs(weights.sum() - 1.0) < 1e-6
        assert (weights >= 0).all()
        
        self.current_weights = weights.copy()


def compute_turnover(
    current_weights: np.ndarray,
    previous_weights: np.ndarray
) -> float:
    """
    Compute portfolio turnover.
    
    Turnover = 0.5 * ||w_t - w_{t-1}||_1
    
    Parameters
    ----------
    current_weights : np.ndarray
        Current weights (N,)
    previous_weights : np.ndarray
        Previous weights (N,)
        
    Returns
    -------
    float
        Turnover
    """
    return 0.5 * np.sum(np.abs(current_weights - previous_weights))


def compute_effective_n_positions(weights: np.ndarray) -> float:
    """
    Compute effective number of positions.
    
    N_eff = 1 / sum(w_i^2)
    
    This measures portfolio concentration. N_eff = N for equal weights,
    and N_eff = 1 for a single position.
    
    Parameters
    ----------
    weights : np.ndarray
        Portfolio weights (N,)
        
    Returns
    -------
    float
        Effective number of positions
    """
    return 1.0 / np.sum(weights ** 2)
