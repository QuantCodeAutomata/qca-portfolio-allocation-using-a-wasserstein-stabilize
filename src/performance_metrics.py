"""
Performance metrics calculation module.

Computes standard risk-adjusted performance metrics for portfolio evaluation.
"""

import numpy as np
import pandas as pd
from typing import Dict


def compute_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """
    Compute annualized Sharpe ratio.
    
    Sharpe = (mean_return - risk_free_rate) / std_return * sqrt(252)
    
    Parameters
    ----------
    returns : np.ndarray
        Daily returns
    risk_free_rate : float
        Daily risk-free rate (default: 0)
        
    Returns
    -------
    float
        Annualized Sharpe ratio
    """
    if len(returns) == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate
    mean_return = np.mean(excess_returns)
    std_return = np.std(excess_returns, ddof=1)
    
    if std_return == 0:
        return 0.0
    
    sharpe = mean_return / std_return * np.sqrt(252)
    
    return sharpe


def compute_sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """
    Compute annualized Sortino ratio.
    
    Sortino = (mean_return - risk_free_rate) / downside_std * sqrt(252)
    
    Downside std only considers returns below the risk-free rate.
    
    Parameters
    ----------
    returns : np.ndarray
        Daily returns
    risk_free_rate : float
        Daily risk-free rate (default: 0)
        
    Returns
    -------
    float
        Annualized Sortino ratio
    """
    if len(returns) == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate
    mean_return = np.mean(excess_returns)
    
    # Downside deviation: only negative excess returns
    downside_returns = excess_returns[excess_returns < 0]
    
    if len(downside_returns) == 0:
        return np.inf if mean_return > 0 else 0.0
    
    downside_std = np.std(downside_returns, ddof=1)
    
    if downside_std == 0:
        return 0.0
    
    sortino = mean_return / downside_std * np.sqrt(252)
    
    return sortino


def compute_max_drawdown(cumulative_returns: np.ndarray) -> float:
    """
    Compute maximum drawdown.
    
    MDD = max_t [(max_{s<=t} cumret_s - cumret_t) / max_{s<=t} cumret_s]
    
    Parameters
    ----------
    cumulative_returns : np.ndarray
        Cumulative returns (1 + cumulative log return)
        
    Returns
    -------
    float
        Maximum drawdown (negative value, e.g., -0.05 for 5% drawdown)
    """
    if len(cumulative_returns) == 0:
        return 0.0
    
    # Running maximum
    running_max = np.maximum.accumulate(cumulative_returns)
    
    # Drawdown at each point
    drawdown = (cumulative_returns - running_max) / running_max
    
    # Maximum drawdown
    max_dd = np.min(drawdown)
    
    return max_dd


def compute_annualized_return(returns: np.ndarray) -> float:
    """
    Compute annualized return.
    
    Parameters
    ----------
    returns : np.ndarray
        Daily returns
        
    Returns
    -------
    float
        Annualized return
    """
    if len(returns) == 0:
        return 0.0
    
    # Cumulative return
    cumulative = np.exp(np.sum(returns))
    
    # Annualize
    n_days = len(returns)
    annualized = cumulative ** (252 / n_days) - 1
    
    return annualized


def compute_annualized_volatility(returns: np.ndarray) -> float:
    """
    Compute annualized volatility.
    
    Parameters
    ----------
    returns : np.ndarray
        Daily returns
        
    Returns
    -------
    float
        Annualized volatility
    """
    if len(returns) == 0:
        return 0.0
    
    daily_vol = np.std(returns, ddof=1)
    annualized_vol = daily_vol * np.sqrt(252)
    
    return annualized_vol


def compute_calmar_ratio(returns: np.ndarray) -> float:
    """
    Compute Calmar ratio.
    
    Calmar = annualized_return / abs(max_drawdown)
    
    Parameters
    ----------
    returns : np.ndarray
        Daily returns
        
    Returns
    -------
    float
        Calmar ratio
    """
    if len(returns) == 0:
        return 0.0
    
    ann_return = compute_annualized_return(returns)
    
    # Compute cumulative returns for drawdown
    cumulative = np.exp(np.cumsum(returns))
    max_dd = compute_max_drawdown(cumulative)
    
    if max_dd == 0:
        return np.inf if ann_return > 0 else 0.0
    
    calmar = ann_return / abs(max_dd)
    
    return calmar


def compute_all_metrics(returns: np.ndarray) -> Dict[str, float]:
    """
    Compute all performance metrics.
    
    Parameters
    ----------
    returns : np.ndarray
        Daily returns
        
    Returns
    -------
    Dict[str, float]
        Dictionary of performance metrics
    """
    cumulative = np.exp(np.cumsum(returns))
    
    metrics = {
        'total_return': cumulative[-1] - 1 if len(cumulative) > 0 else 0.0,
        'annualized_return': compute_annualized_return(returns),
        'annualized_volatility': compute_annualized_volatility(returns),
        'sharpe_ratio': compute_sharpe_ratio(returns),
        'sortino_ratio': compute_sortino_ratio(returns),
        'max_drawdown': compute_max_drawdown(cumulative),
        'calmar_ratio': compute_calmar_ratio(returns),
        'n_days': len(returns)
    }
    
    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Performance Metrics"):
    """
    Print performance metrics in a formatted table.
    
    Parameters
    ----------
    metrics : Dict[str, float]
        Dictionary of performance metrics
    title : str
        Title for the metrics table
    """
    print(f"\n{title}")
    print("=" * 50)
    print(f"Total Return:          {metrics['total_return']:>10.2%}")
    print(f"Annualized Return:     {metrics['annualized_return']:>10.2%}")
    print(f"Annualized Volatility: {metrics['annualized_volatility']:>10.2%}")
    print(f"Sharpe Ratio:          {metrics['sharpe_ratio']:>10.2f}")
    print(f"Sortino Ratio:         {metrics['sortino_ratio']:>10.2f}")
    print(f"Maximum Drawdown:      {metrics['max_drawdown']:>10.2%}")
    print(f"Calmar Ratio:          {metrics['calmar_ratio']:>10.2f}")
    print(f"Number of Days:        {metrics['n_days']:>10d}")
    print("=" * 50)
