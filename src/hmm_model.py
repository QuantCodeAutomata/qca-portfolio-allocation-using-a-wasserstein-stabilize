"""
Hidden Markov Model fitting and inference module.

Implements Gaussian HMM fitting using the hmmlearn library with stability enhancements:
- Multiple random initializations
- Covariance regularization
- Fixed random seed for reproducibility
"""

import numpy as np
import pandas as pd
from hmmlearn import hmm
from typing import Tuple, Dict
import warnings


class GaussianHMMModel:
    """
    Gaussian Hidden Markov Model wrapper with stability enhancements.
    """
    
    def __init__(
        self,
        n_components: int,
        n_iter: int = 100,
        tol: float = 1e-4,
        random_state: int = 42,
        covariance_type: str = "full",
        reg_covar: float = 1e-6
    ):
        """
        Initialize Gaussian HMM.
        
        Parameters
        ----------
        n_components : int
            Number of hidden states (K)
        n_iter : int
            Maximum number of EM iterations
        tol : float
            Convergence threshold
        random_state : int
            Random seed for reproducibility
        covariance_type : str
            Type of covariance matrix ('full', 'diag', 'spherical', 'tied')
        reg_covar : float
            Regularization value added to covariance diagonal
        """
        self.n_components = n_components
        self.n_iter = n_iter
        self.tol = tol
        self.random_state = random_state
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.model = None
        self.log_likelihood = None
    
    def fit(self, X: np.ndarray, n_init: int = 5) -> 'GaussianHMMModel':
        """
        Fit HMM using multiple random initializations.
        
        Selects the fit with the highest log-likelihood to avoid local optima.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features)
        n_init : int
            Number of random initializations
            
        Returns
        -------
        GaussianHMMModel
            Fitted model (self)
        """
        best_model = None
        best_ll = -np.inf
        
        for i in range(n_init):
            # Create model with different random state
            model = hmm.GaussianHMM(
                n_components=self.n_components,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                tol=self.tol,
                random_state=self.random_state + i,
                init_params="stmc",
                params="stmc"
            )
            
            # Add regularization
            model.covars_prior = self.reg_covar
            
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    warnings.filterwarnings("ignore", message=".*not converging.*")
                    model.fit(X)
                
                # Compute log-likelihood
                ll = model.score(X)
                
                if ll > best_ll:
                    best_ll = ll
                    best_model = model
            except Exception as e:
                # Skip failed fits
                continue
        
        if best_model is None:
            raise ValueError(f"All {n_init} initializations failed for K={self.n_components}")
        
        self.model = best_model
        self.log_likelihood = best_ll
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Compute one-step-ahead predicted regime probabilities.
        
        For each time t, computes P(z_t = k | x_1, ..., x_{t-1}).
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features)
            
        Returns
        -------
        np.ndarray
            Predicted probabilities of shape (n_samples, n_components)
        """
        if self.model is None:
            raise ValueError("Model must be fitted before prediction")
        
        # Use forward algorithm to get filtered probabilities
        # Then predict one step ahead using transition matrix
        log_prob, posteriors = self.model.score_samples(X)
        
        # One-step-ahead prediction: p(z_t | x_{1:t-1}) = sum_k p(z_{t-1}=k | x_{1:t-1}) * p(z_t | z_{t-1}=k)
        predicted_probs = np.zeros_like(posteriors)
        
        # First time step: use initial state distribution
        predicted_probs[0] = self.model.startprob_
        
        # Subsequent time steps: use transition matrix
        for t in range(1, len(X)):
            predicted_probs[t] = posteriors[t-1] @ self.model.transmat_
        
        return predicted_probs
    
    def get_parameters(self) -> Dict[str, np.ndarray]:
        """
        Get fitted HMM parameters.
        
        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary containing:
            - 'means': Component means (n_components, n_features)
            - 'covariances': Component covariances (n_components, n_features, n_features)
            - 'transmat': Transition matrix (n_components, n_components)
            - 'startprob': Initial state distribution (n_components,)
        """
        if self.model is None:
            raise ValueError("Model must be fitted before accessing parameters")
        
        return {
            'means': self.model.means_,
            'covariances': self.model.covars_,
            'transmat': self.model.transmat_,
            'startprob': self.model.startprob_
        }
    
    def score(self, X: np.ndarray) -> float:
        """
        Compute log-likelihood of data under the model.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features)
            
        Returns
        -------
        float
            Log-likelihood
        """
        if self.model is None:
            raise ValueError("Model must be fitted before scoring")
        
        return self.model.score(X)
    
    def score_samples(self, X: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Compute log-likelihood and posterior probabilities.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features)
            
        Returns
        -------
        Tuple[float, np.ndarray]
            (log_likelihood, posteriors)
            posteriors has shape (n_samples, n_components)
        """
        if self.model is None:
            raise ValueError("Model must be fitted before scoring")
        
        return self.model.score_samples(X)


def fit_hmm(
    X: np.ndarray,
    n_components: int,
    n_init: int = 5,
    random_state: int = 42
) -> GaussianHMMModel:
    """
    Fit a Gaussian HMM to data.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features)
    n_components : int
        Number of hidden states
    n_init : int
        Number of random initializations
    random_state : int
        Random seed
        
    Returns
    -------
    GaussianHMMModel
        Fitted HMM model
    """
    model = GaussianHMMModel(
        n_components=n_components,
        random_state=random_state
    )
    model.fit(X, n_init=n_init)
    
    return model


def compute_one_step_ahead_likelihood(
    model: GaussianHMMModel,
    X: np.ndarray,
    validation_indices: np.ndarray
) -> float:
    """
    Compute one-step-ahead predictive log-likelihood over validation set.
    
    For each time t in validation set, computes log p(x_t | x_1, ..., x_{t-1}).
    
    Parameters
    ----------
    model : GaussianHMMModel
        Fitted HMM model
    X : np.ndarray
        Full feature matrix (including history before validation)
    validation_indices : np.ndarray
        Indices of validation samples
        
    Returns
    -------
    float
        Sum of one-step-ahead log-likelihoods over validation set
    """
    from scipy.stats import multivariate_normal
    
    # Get model parameters
    params = model.get_parameters()
    means = params['means']
    covars = params['covariances']
    
    # Get predicted probabilities for all time steps
    predicted_probs = model.predict_proba(X)
    
    # Compute one-step-ahead likelihood for validation indices
    total_ll = 0.0
    
    for t in validation_indices:
        # Predicted regime probabilities at time t
        p_z_t = predicted_probs[t]
        
        # Observation at time t
        x_t = X[t]
        
        # Compute likelihood: p(x_t | x_{1:t-1}) = sum_k p(z_t=k | x_{1:t-1}) * p(x_t | z_t=k)
        likelihood = 0.0
        for k in range(len(p_z_t)):
            # Component likelihood
            component_ll = multivariate_normal.pdf(
                x_t,
                mean=means[k],
                cov=covars[k],
                allow_singular=True
            )
            likelihood += p_z_t[k] * component_ll
        
        # Add log-likelihood (with small epsilon to avoid log(0))
        total_ll += np.log(likelihood + 1e-10)
    
    return total_ll
