"""
Model order selection module.

Implements strictly causal predictive model-order selection to determine
the optimal number of HMM states (K) at each selection point.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List
from src.hmm_model import fit_hmm, compute_one_step_ahead_likelihood


def select_optimal_k(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 8,
    validation_length: int = 252,
    lambda_k: float = 0.1,
    random_state: int = 42
) -> Tuple[int, dict]:
    """
    Select optimal number of HMM states using predictive log-likelihood.
    
    For each candidate K, fits a K-state HMM on historical data and evaluates
    one-step-ahead predictive log-likelihood on a validation slice.
    
    Objective: max_K [PredLL(K) - lambda_K * Complexity(K)]
    where Complexity(K) = K (proportional to number of states).
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features)
        Should contain all historical data up to current time t-1
    k_min : int
        Minimum number of states to consider
    k_max : int
        Maximum number of states to consider
    validation_length : int
        Length of validation slice in days (default: 252 = 1 year)
    lambda_k : float
        Complexity penalty coefficient
    random_state : int
        Random seed for reproducibility
        
    Returns
    -------
    Tuple[int, dict]
        (optimal_k, selection_info)
        selection_info contains scores for all K values
    """
    n_samples = len(X)
    
    # Define validation slice: last validation_length samples
    if n_samples <= validation_length:
        # If not enough data, use last 50% as validation
        val_start = n_samples // 2
    else:
        val_start = n_samples - validation_length
    
    validation_indices = np.arange(val_start, n_samples)
    
    # Evaluate each candidate K
    scores = {}
    pred_lls = {}
    complexities = {}
    
    for k in range(k_min, k_max + 1):
        try:
            # Fit K-state HMM on all historical data
            model = fit_hmm(X, n_components=k, n_init=2, random_state=random_state)
            
            # Compute one-step-ahead predictive log-likelihood on validation set
            pred_ll = compute_one_step_ahead_likelihood(model, X, validation_indices)
            
            # Compute complexity penalty
            complexity = k
            
            # Compute penalized score
            score = pred_ll - lambda_k * complexity
            
            scores[k] = score
            pred_lls[k] = pred_ll
            complexities[k] = complexity
            
        except Exception as e:
            # If fitting fails, assign very low score
            scores[k] = -np.inf
            pred_lls[k] = -np.inf
            complexities[k] = k
    
    # Select K with highest score
    optimal_k = max(scores, key=scores.get)
    
    selection_info = {
        'scores': scores,
        'pred_lls': pred_lls,
        'complexities': complexities,
        'optimal_k': optimal_k,
        'validation_length': len(validation_indices)
    }
    
    return optimal_k, selection_info


class ModelOrderSelector:
    """
    Manages periodic model order selection during backtest.
    """
    
    def __init__(
        self,
        k_min: int = 2,
        k_max: int = 8,
        selection_frequency: int = 5,
        validation_length: int = 252,
        lambda_k: float = 0.1,
        random_state: int = 42
    ):
        """
        Initialize model order selector.
        
        Parameters
        ----------
        k_min : int
            Minimum number of states
        k_max : int
            Maximum number of states
        selection_frequency : int
            Number of days between selections (default: 5 = weekly)
        validation_length : int
            Length of validation slice in days
        lambda_k : float
            Complexity penalty coefficient
        random_state : int
            Random seed
        """
        self.k_min = k_min
        self.k_max = k_max
        self.selection_frequency = selection_frequency
        self.validation_length = validation_length
        self.lambda_k = lambda_k
        self.random_state = random_state
        
        self.current_k = k_min  # Start with minimum K
        self.selection_history = []
        self.days_since_selection = 0
    
    def should_select(self, day_index: int) -> bool:
        """
        Determine if model order selection should be performed.
        
        Parameters
        ----------
        day_index : int
            Current day index in backtest
            
        Returns
        -------
        bool
            True if selection should be performed
        """
        # Select on first day and then every selection_frequency days
        if day_index == 0:
            return True
        
        self.days_since_selection += 1
        
        if self.days_since_selection >= self.selection_frequency:
            self.days_since_selection = 0
            return True
        
        return False
    
    def select(self, X: np.ndarray) -> int:
        """
        Perform model order selection.
        
        Parameters
        ----------
        X : np.ndarray
            Historical feature matrix
            
        Returns
        -------
        int
            Selected number of states
        """
        optimal_k, selection_info = select_optimal_k(
            X,
            k_min=self.k_min,
            k_max=self.k_max,
            validation_length=self.validation_length,
            lambda_k=self.lambda_k,
            random_state=self.random_state
        )
        
        self.current_k = optimal_k
        self.selection_history.append(selection_info)
        
        return optimal_k
    
    def get_current_k(self) -> int:
        """
        Get current number of states.
        
        Returns
        -------
        int
            Current K value
        """
        return self.current_k
    
    def get_selection_history(self) -> List[dict]:
        """
        Get history of all model order selections.
        
        Returns
        -------
        List[dict]
            List of selection info dictionaries
        """
        return self.selection_history
