"""
Data loading and preprocessing module.

This module handles downloading daily adjusted close prices from Yahoo Finance
and preprocessing the data to ensure a consistent calendar across all assets.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from typing import List, Tuple
from datetime import datetime


def download_data(
    tickers: List[str],
    start_date: str,
    end_date: str,
    cache_path: str = None
) -> pd.DataFrame:
    """
    Download daily adjusted close prices from Yahoo Finance.
    
    Parameters
    ----------
    tickers : List[str]
        List of ticker symbols to download
    start_date : str
        Start date in 'YYYY-MM-DD' format
    end_date : str
        End date in 'YYYY-MM-DD' format
    cache_path : str, optional
        Path to cache the downloaded data
        
    Returns
    -------
    pd.DataFrame
        DataFrame with dates as index and tickers as columns
    """
    print(f"Downloading data for {tickers} from {start_date} to {end_date}...")
    
    # Download data
    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=True
    )
    
    # Extract close prices
    if len(tickers) == 1:
        prices = data[['Close']].copy()
        prices.columns = tickers
    else:
        prices = data['Close'].copy()
    
    # Ensure column order matches input tickers
    prices = prices[tickers]
    
    print(f"Downloaded {len(prices)} rows of data")
    
    # Cache if path provided
    if cache_path:
        prices.to_csv(cache_path)
        print(f"Cached data to {cache_path}")
    
    return prices


def preprocess_data(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess price data by handling missing values.
    
    Uses intersection calendar: keeps only dates where all assets have data.
    
    Parameters
    ----------
    prices : pd.DataFrame
        Raw price data with dates as index and tickers as columns
        
    Returns
    -------
    pd.DataFrame
        Cleaned price data with no missing values
    """
    print(f"Preprocessing data...")
    print(f"Initial shape: {prices.shape}")
    print(f"Missing values per asset:\n{prices.isna().sum()}")
    
    # Drop rows with any missing values (intersection calendar)
    clean_prices = prices.dropna()
    
    print(f"After removing missing values: {clean_prices.shape}")
    print(f"Date range: {clean_prices.index[0]} to {clean_prices.index[-1]}")
    
    # Validate no missing values remain
    assert clean_prices.isna().sum().sum() == 0, "Missing values still present"
    
    # Validate all prices are positive
    assert (clean_prices > 0).all().all(), "Non-positive prices detected"
    
    return clean_prices


def load_and_prepare_data(
    tickers: List[str] = None,
    start_date: str = "2005-01-01",
    end_date: str = "2026-12-31",
    cache_path: str = None
) -> pd.DataFrame:
    """
    Load and prepare data for the experiment.
    
    Default tickers match the experiment specification:
    - SPY: S&P 500 Index proxy
    - AGG: Broad bond index
    - GLD: Gold
    - USO: Oil
    - UUP: U.S. Dollar index
    
    Parameters
    ----------
    tickers : List[str], optional
        List of ticker symbols. Defaults to experiment specification.
    start_date : str
        Start date in 'YYYY-MM-DD' format
    end_date : str
        End date in 'YYYY-MM-DD' format
    cache_path : str, optional
        Path to cache the downloaded data
        
    Returns
    -------
    pd.DataFrame
        Preprocessed price data ready for feature engineering
    """
    if tickers is None:
        tickers = ["SPY", "AGG", "GLD", "USO", "UUP"]
    
    # Download data
    prices = download_data(tickers, start_date, end_date, cache_path)
    
    # Preprocess
    clean_prices = preprocess_data(prices)
    
    return clean_prices


def split_train_test(
    data: pd.DataFrame,
    oos_start_date: str = "2023-01-01"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into in-sample (training) and out-of-sample (test) periods.
    
    Parameters
    ----------
    data : pd.DataFrame
        Full dataset with dates as index
    oos_start_date : str
        Start date of out-of-sample period in 'YYYY-MM-DD' format
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (in_sample_data, out_of_sample_data)
    """
    oos_start = pd.Timestamp(oos_start_date)
    
    in_sample = data[data.index < oos_start]
    out_of_sample = data[data.index >= oos_start]
    
    print(f"\nData split:")
    print(f"In-sample: {in_sample.index[0]} to {in_sample.index[-1]} ({len(in_sample)} days)")
    if len(out_of_sample) > 0:
        print(f"Out-of-sample: {out_of_sample.index[0]} to {out_of_sample.index[-1]} ({len(out_of_sample)} days)")
    else:
        print(f"Out-of-sample: empty (0 days)")
    
    return in_sample, out_of_sample
