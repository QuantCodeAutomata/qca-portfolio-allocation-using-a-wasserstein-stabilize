"""
Tests for HMM model module.
"""

import pytest
import numpy as np
from src.hmm_model import GaussianHMMModel, fit_hmm, compute_one_step_ahead_likelihood


def test_gaussian_hmm_fit_succeeds():
    """Test that HMM fitting succeeds on valid data."""
    np.random.seed(42)
    X = np.random.randn(200, 5)
    
    model = GaussianHMMModel(n_components=3, random_state=42)
    model.fit(X, n_init=2)
    
    # Model should be fitted
    assert model.model is not None
    assert model.log_likelihood is not None


def test_gaussian_hmm_predict_proba_shape():
    """Test that predict_proba returns correct shape."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    
    model = GaussianHMMModel(n_components=3, random_state=42)
    model.fit(X, n_init=2)
    
    probs = model.predict_proba(X)
    
    # Should have shape (n_samples, n_components)
    assert probs.shape == (100, 3)
    
    # Probabilities should sum to 1 for each time step
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_gaussian_hmm_predict_proba_range():
    """Test that predicted probabilities are in [0, 1]."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    
    model = GaussianHMMModel(n_components=2, random_state=42)
    model.fit(X, n_init=2)
    
    probs = model.predict_proba(X)
    
    # All probabilities should be in [0, 1]
    assert (probs >= 0).all()
    assert (probs <= 1).all()


def test_gaussian_hmm_get_parameters():
    """Test that get_parameters returns correct structure."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    
    model = GaussianHMMModel(n_components=3, random_state=42)
    model.fit(X, n_init=2)
    
    params = model.get_parameters()
    
    # Check keys
    assert 'means' in params
    assert 'covariances' in params
    assert 'transmat' in params
    assert 'startprob' in params
    
    # Check shapes
    assert params['means'].shape == (3, 5)
    assert params['covariances'].shape == (3, 5, 5)
    assert params['transmat'].shape == (3, 3)
    assert params['startprob'].shape == (3,)


def test_fit_hmm_wrapper():
    """Test the fit_hmm wrapper function."""
    np.random.seed(42)
    X = np.random.randn(150, 4)
    
    model = fit_hmm(X, n_components=2, n_init=2, random_state=42)
    
    # Should return fitted model
    assert isinstance(model, GaussianHMMModel)
    assert model.model is not None


def test_compute_one_step_ahead_likelihood_returns_scalar():
    """Test that one-step-ahead likelihood returns a scalar."""
    np.random.seed(42)
    X = np.random.randn(200, 5)
    
    model = fit_hmm(X, n_components=3, n_init=2, random_state=42)
    
    # Use last 50 samples as validation
    validation_indices = np.arange(150, 200)
    
    ll = compute_one_step_ahead_likelihood(model, X, validation_indices)
    
    # Should be a scalar
    assert isinstance(ll, (float, np.floating))


def test_hmm_covariance_regularization():
    """Test that covariance regularization prevents singularity."""
    np.random.seed(42)
    # Create data with potential singularity issues
    X = np.random.randn(100, 3)
    X[:, 2] = X[:, 0] + 0.01 * np.random.randn(100)  # Nearly collinear
    
    model = GaussianHMMModel(n_components=2, random_state=42, reg_covar=1e-6)
    
    # Should not raise error
    model.fit(X, n_init=2)
    
    assert model.model is not None


def test_hmm_multiple_initializations_selects_best():
    """Test that multiple initializations select the best fit."""
    np.random.seed(42)
    X = np.random.randn(150, 4)
    
    model = GaussianHMMModel(n_components=3, random_state=42)
    model.fit(X, n_init=5)
    
    # Should have selected a model
    assert model.model is not None
    assert model.log_likelihood is not None
    
    # Log-likelihood should be finite
    assert np.isfinite(model.log_likelihood)
