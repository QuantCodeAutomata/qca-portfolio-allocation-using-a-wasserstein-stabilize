"""
Backtest engine module.

Implements the main strictly causal out-of-sample backtest loop.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from src.hmm_model import fit_hmm
from src.model_selection import ModelOrderSelector
from src.wasserstein_tracker import WassersteinTemplateTracker
from src.mvo_optimizer import MVOOptimizer, compute_turnover, compute_effective_n_positions
from src.feature_engineering import get_feature_indices


def extract_return_moments(
    template_means: np.ndarray,
    template_covars: np.ndarray,
    n_assets: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract return mean and covariance from template parameters.
    
    Templates are fit on 3N features (returns, std, mean for N assets).
    For MVO, we only need the N return features.
    
    Assumes features are ordered as: [asset1_return, asset1_std, asset1_mean, ...]
    
    Parameters
    ----------
    template_means : np.ndarray
        Template means (G, 3N)
    template_covars : np.ndarray
        Template covariances (G, 3N, 3N)
    n_assets : int
        Number of assets
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (return_means, return_covars)
        return_means: (G, N)
        return_covars: (G, N, N)
    """
    # Get indices of return features
    return_indices, _, _ = get_feature_indices(n_assets)
    
    # Extract return sub-vectors and sub-matrices
    return_means = template_means[:, return_indices]
    return_covars = template_covars[:, return_indices, :][:, :, return_indices]
    
    return return_means, return_covars


def aggregate_moments(
    template_probs: np.ndarray,
    template_means: np.ndarray,
    template_covars: np.ndarray,
    n_assets: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute probability-weighted expected returns and covariance.
    
    mu_t = sum_g p_{t,g} * mu_g[returns]
    Sigma_t = sum_g p_{t,g} * Sigma_g[returns]
    
    Parameters
    ----------
    template_probs : np.ndarray
        Template probabilities (G,)
    template_means : np.ndarray
        Template means (G, 3N)
    template_covars : np.ndarray
        Template covariances (G, 3N, 3N)
    n_assets : int
        Number of assets
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (expected_returns, expected_covariance)
        expected_returns: (N,)
        expected_covariance: (N, N)
    """
    # Extract return moments
    return_means, return_covars = extract_return_moments(
        template_means,
        template_covars,
        n_assets
    )
    
    # Weighted average
    expected_returns = np.sum(
        return_means * template_probs[:, np.newaxis],
        axis=0
    )
    
    expected_covariance = np.sum(
        return_covars * template_probs[:, np.newaxis, np.newaxis],
        axis=0
    )
    
    return expected_returns, expected_covariance


class BacktestEngine:
    """
    Main backtest engine for Wasserstein-stabilized HMM portfolio allocation.
    """
    
    def __init__(
        self,
        n_assets: int,
        n_templates: int = 6,
        k_min: int = 2,
        k_max: int = 8,
        selection_frequency: int = 5,
        validation_length: int = 252,
        lambda_k: float = 0.1,
        gamma: float = 1.0,
        tau: float = 0.001,
        w_max: float = 0.5,
        smoothing_rate: float = 0.1,
        random_state: int = 42
    ):
        """
        Initialize backtest engine.
        
        Parameters
        ----------
        n_assets : int
            Number of assets
        n_templates : int
            Number of persistent templates
        k_min : int
            Minimum number of HMM states
        k_max : int
            Maximum number of HMM states
        selection_frequency : int
            Days between model order selections
        validation_length : int
            Validation slice length for model selection
        lambda_k : float
            Complexity penalty for model selection
        gamma : float
            Risk aversion parameter for MVO
        tau : float
            Transaction cost penalty for MVO
        w_max : float
            Maximum position size
        smoothing_rate : float
            Template update smoothing rate
        random_state : int
            Random seed
        """
        self.n_assets = n_assets
        self.n_features = 3 * n_assets  # returns, std, mean for each asset
        self.random_state = random_state
        
        # Initialize components
        self.model_selector = ModelOrderSelector(
            k_min=k_min,
            k_max=k_max,
            selection_frequency=selection_frequency,
            validation_length=validation_length,
            lambda_k=lambda_k,
            random_state=random_state
        )
        
        self.template_tracker = WassersteinTemplateTracker(
            n_templates=n_templates,
            n_features=self.n_features,
            smoothing_rate=smoothing_rate
        )
        
        self.optimizer = MVOOptimizer(
            n_assets=n_assets,
            gamma=gamma,
            tau=tau,
            w_max=w_max
        )
        
        # Results storage
        self.results = {
            'dates': [],
            'weights': [],
            'returns': [],
            'turnover': [],
            'n_eff': [],
            'k_values': [],
            'template_probs': []
        }
    
    def initialize_templates(self, X_init: np.ndarray):
        """
        Initialize templates using an initial calibration window.
        
        Parameters
        ----------
        X_init : np.ndarray
            Initial feature data for template initialization
        """
        print("Initializing templates...")
        
        # Fit initial HMM with n_templates states
        initial_model = fit_hmm(
            X_init,
            n_components=self.template_tracker.n_templates,
            n_init=2,  # Reduced for speed
            random_state=self.random_state
        )
        
        # Get parameters
        params = initial_model.get_parameters()
        
        # Initialize templates
        self.template_tracker.initialize_templates(
            params['means'],
            params['covariances']
        )
        
        print(f"Templates initialized with {self.template_tracker.n_templates} components")
    
    def run_backtest(
        self,
        features: pd.DataFrame,
        returns: pd.DataFrame,
        init_end_date: str = "2007-12-31"
    ) -> pd.DataFrame:
        """
        Run the full out-of-sample backtest.
        
        Parameters
        ----------
        features : pd.DataFrame
            Full feature matrix with dates as index
        returns : pd.DataFrame
            Return data (for realized returns) with dates as index
        init_end_date : str
            End date of initialization period
            
        Returns
        -------
        pd.DataFrame
            Backtest results with columns: date, weights, returns, turnover, etc.
        """
        print("\n" + "="*60)
        print("Starting Backtest")
        print("="*60)
        
        # Split initialization and backtest periods
        init_end = pd.Timestamp(init_end_date)
        X_init = features[features.index <= init_end].values
        
        # Initialize templates
        self.initialize_templates(X_init)
        
        # Get backtest dates (after initialization)
        backtest_dates = features[features.index > init_end].index
        
        print(f"\nBacktest period: {backtest_dates[0]} to {backtest_dates[-1]}")
        print(f"Number of days: {len(backtest_dates)}")
        
        # Main backtest loop
        for i, date in enumerate(backtest_dates):
            if i % 50 == 0:
                print(f"Processing day {i+1}/{len(backtest_dates)}: {date.date()}")
            
            # Get historical data up to t-1
            hist_features = features[features.index < date]
            X_hist = hist_features.values
            
            # Model order selection (if scheduled)
            if self.model_selector.should_select(i):
                k_t = self.model_selector.select(X_hist)
                print(f"  Day {i+1}: Selected K = {k_t}")
            else:
                k_t = self.model_selector.get_current_k()
            
            # Fit HMM with current K
            try:
                hmm_model = fit_hmm(
                    X_hist,
                    n_components=k_t,
                    n_init=2,  # Reduced for speed
                    random_state=self.random_state
                )
                
                # Get one-step-ahead predicted probabilities
                component_probs = hmm_model.predict_proba(X_hist)[-1]  # Last time step
                
                # Get component parameters
                params = hmm_model.get_parameters()
                
                # Process through template tracker
                template_probs, assignments = self.template_tracker.process_hmm_fit(
                    params['means'],
                    params['covariances'],
                    component_probs
                )
                
            except Exception as e:
                print(f"  Warning: HMM fitting failed at day {i+1}: {e}")
                # Use equal template probabilities as fallback
                template_probs = np.ones(self.template_tracker.n_templates) / self.template_tracker.n_templates
            
            # Get template parameters
            template_means, template_covars = self.template_tracker.get_template_parameters()
            
            # Aggregate moments
            expected_returns, expected_covariance = aggregate_moments(
                template_probs,
                template_means,
                template_covars,
                self.n_assets
            )
            
            # Optimize portfolio
            previous_weights = self.optimizer.get_current_weights()
            new_weights = self.optimizer.optimize(expected_returns, expected_covariance)
            
            # Compute diagnostics
            turnover = compute_turnover(new_weights, previous_weights)
            n_eff = compute_effective_n_positions(new_weights)
            
            # Get realized return for day t
            realized_return = returns.loc[date].values @ new_weights
            
            # Store results
            self.results['dates'].append(date)
            self.results['weights'].append(new_weights.copy())
            self.results['returns'].append(realized_return)
            self.results['turnover'].append(turnover)
            self.results['n_eff'].append(n_eff)
            self.results['k_values'].append(k_t)
            self.results['template_probs'].append(template_probs.copy())
        
        print("\nBacktest completed!")
        
        # Convert results to DataFrame
        results_df = self._create_results_dataframe()
        
        return results_df
    
    def _create_results_dataframe(self) -> pd.DataFrame:
        """
        Create a DataFrame from backtest results.
        
        Returns
        -------
        pd.DataFrame
            Results with dates as index
        """
        # Create base DataFrame
        df = pd.DataFrame({
            'date': self.results['dates'],
            'return': self.results['returns'],
            'turnover': self.results['turnover'],
            'n_eff': self.results['n_eff'],
            'k_value': self.results['k_values']
        })
        df.set_index('date', inplace=True)
        
        # Add weight columns
        weight_cols = [f'weight_{i}' for i in range(self.n_assets)]
        weights_df = pd.DataFrame(
            self.results['weights'],
            index=df.index,
            columns=weight_cols
        )
        df = pd.concat([df, weights_df], axis=1)
        
        # Add template probability columns
        template_cols = [f'template_prob_{i}' for i in range(self.template_tracker.n_templates)]
        template_df = pd.DataFrame(
            self.results['template_probs'],
            index=df.index,
            columns=template_cols
        )
        df = pd.concat([df, template_df], axis=1)
        
        return df
