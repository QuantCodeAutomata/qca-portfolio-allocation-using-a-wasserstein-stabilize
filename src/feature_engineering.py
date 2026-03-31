"""
Feature engineering module.

Computes the three features for each asset as specified in the methodology:
1. Daily log returns
2. 60-day rolling standard deviation of log returns
3. 20-day rolling mean of log returns
"""

import pandas as pd
import numpy as np
from typing import Tuple


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns.
    
    r_t = log(P_t) - log(P_{t-1})
    
    Parameters
    ----------
    prices : pd.DataFrame
        Price data with dates as index and tickers as columns
        
    Returns
    -------
    pd.DataFrame
        Log returns with same structure as input
    """
    log_returns = np.log(prices) - np.log(prices.shift(1))
    return log_returns


def compute_rolling_std(returns: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """
    Compute rolling standard deviation of returns.
    
    Parameters
    ----------
    returns : pd.DataFrame
        Return data with dates as index and tickers as columns
    window : int
        Rolling window size in days (default: 60)
        
    Returns
    -------
    pd.DataFrame
        Rolling standard deviation with same structure as input
    """
    rolling_std = returns.rolling(window=window, min_periods=window).std()
    return rolling_std


def compute_rolling_mean(returns: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Compute rolling mean of returns.
    
    Parameters
    ----------
    returns : pd.DataFrame
        Return data with dates as index and tickers as columns
    window : int
        Rolling window size in days (default: 20)
        
    Returns
    -------
    pd.DataFrame
        Rolling mean with same structure as input
    """
    rolling_mean = returns.rolling(window=window, min_periods=window).mean()
    return rolling_mean


def compute_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all features for HMM input.
    
    For each of N assets, computes:
    1. Daily log returns
    2. 60-day rolling standard deviation of log returns
    3. 20-day rolling mean of log returns
    
    The resulting feature vector x_t is in R^(3N).
    
    Parameters
    ----------
    prices : pd.DataFrame
        Price data with dates as index and tickers as columns (N assets)
        
    Returns
    -------
    pd.DataFrame
        Feature matrix with dates as index and 3N columns.
        Columns are named: {ticker}_return, {ticker}_std60, {ticker}_mean20
    """
    n_assets = len(prices.columns)
    
    # Compute log returns
    log_returns = compute_log_returns(prices)
    
    # Compute rolling statistics
    rolling_std = compute_rolling_std(log_returns, window=60)
    rolling_mean = compute_rolling_mean(log_returns, window=20)
    
    # Concatenate features
    features_list = []
    feature_names = []
    
    for ticker in prices.columns:
        # Return feature
        features_list.append(log_returns[ticker])
        feature_names.append(f"{ticker}_return")
        
        # Std feature
        features_list.append(rolling_std[ticker])
        feature_names.append(f"{ticker}_std60")
        
        # Mean feature
        features_list.append(rolling_mean[ticker])
        feature_names.append(f"{ticker}_mean20")
    
    # Combine into single DataFrame
    features = pd.concat(features_list, axis=1)
    features.columns = feature_names
    
    # Drop rows with NaN (from rolling windows)
    features = features.dropna()
    
    print(f"Computed features: {features.shape}")
    print(f"Feature dimension: {len(feature_names)} (3 × {n_assets} assets)")
    if len(features) > 0:
        print(f"Valid feature dates: {features.index[0]} to {features.index[-1]}")
    else:
        print(f"Valid feature dates: none (insufficient data for rolling windows)")
    
    return features


def extract_return_features(features: pd.DataFrame) -> pd.DataFrame:
    """
    Extract only the return features from the full feature matrix.
    
    This is used for portfolio optimization, which only needs the N return features,
    not the full 3N feature vector.
    
    Parameters
    ----------
    features : pd.DataFrame
        Full feature matrix with 3N columns
        
    Returns
    -------
    pd.DataFrame
        Return features only (N columns)
    """
    return_cols = [col for col in features.columns if col.endswith('_return')]
    return features[return_cols]


def get_feature_indices(n_assets: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get indices for each feature type in the concatenated feature vector.
    
    Features are ordered as: [asset1_return, asset1_std, asset1_mean, 
                               asset2_return, asset2_std, asset2_mean, ...]
    
    Parameters
    ----------
    n_assets : int
        Number of assets
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        (return_indices, std_indices, mean_indices)
    """
    return_indices = np.arange(0, 3 * n_assets, 3)
    std_indices = np.arange(1, 3 * n_assets, 3)
    mean_indices = np.arange(2, 3 * n_assets, 3)
    
    return return_indices, std_indices, mean_indices
