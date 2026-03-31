"""
Tests for Wasserstein template tracking module.
"""

import pytest
import numpy as np
from src.wasserstein_tracker import (
    wasserstein_distance_gaussian,
    WassersteinTemplateTracker
)


def test_wasserstein_distance_identical_gaussians():
    """Test that Wasserstein distance is zero for identical Gaussians."""
    mu = np.array([1.0, 2.0, 3.0])
    sigma = np.eye(3)
    
    dist = wasserstein_distance_gaussian(mu, sigma, mu, sigma)
    
    assert np.isclose(dist, 0.0, atol=1e-6)


def test_wasserstein_distance_symmetric():
    """Test that Wasserstein distance is symmetric."""
    mu1 = np.array([0.0, 0.0])
    sigma1 = np.eye(2)
    
    mu2 = np.array([1.0, 1.0])
    sigma2 = 2 * np.eye(2)
    
    dist1 = wasserstein_distance_gaussian(mu1, sigma1, mu2, sigma2)
    dist2 = wasserstein_distance_gaussian(mu2, sigma2, mu1, sigma1)
    
    assert np.isclose(dist1, dist2)


def test_wasserstein_distance_non_negative():
    """Test that Wasserstein distance is always non-negative."""
    np.random.seed(42)
    
    for _ in range(10):
        d = 3
        mu1 = np.random.randn(d)
        mu2 = np.random.randn(d)
        
        # Generate random positive definite matrices
        A1 = np.random.randn(d, d)
        sigma1 = A1 @ A1.T + np.eye(d)
        
        A2 = np.random.randn(d, d)
        sigma2 = A2 @ A2.T + np.eye(d)
        
        dist = wasserstein_distance_gaussian(mu1, sigma1, mu2, sigma2)
        
        assert dist >= 0


def test_template_tracker_initialization():
    """Test template tracker initialization."""
    tracker = WassersteinTemplateTracker(
        n_templates=5,
        n_features=10,
        smoothing_rate=0.1
    )
    
    assert tracker.n_templates == 5
    assert tracker.n_features == 10
    assert not tracker.initialized


def test_template_tracker_initialize_templates():
    """Test template initialization."""
    np.random.seed(42)
    
    n_templates = 3
    n_features = 5
    
    tracker = WassersteinTemplateTracker(n_templates, n_features)
    
    means = np.random.randn(n_templates, n_features)
    covars = np.array([np.eye(n_features) for _ in range(n_templates)])
    
    tracker.initialize_templates(means, covars)
    
    assert tracker.initialized
    assert len(tracker.templates) == n_templates


def test_template_tracker_match_components():
    """Test component-to-template matching."""
    np.random.seed(42)
    
    n_templates = 3
    n_features = 4
    
    tracker = WassersteinTemplateTracker(n_templates, n_features)
    
    # Initialize with well-separated templates
    template_means = np.array([
        [0, 0, 0, 0],
        [5, 5, 5, 5],
        [-5, -5, -5, -5]
    ], dtype=float)
    template_covars = np.array([np.eye(n_features) for _ in range(n_templates)])
    
    tracker.initialize_templates(template_means, template_covars)
    
    # Create components close to templates
    component_means = np.array([
        [0.1, 0.1, 0.1, 0.1],  # Close to template 0
        [5.1, 5.1, 5.1, 5.1],  # Close to template 1
    ])
    component_covars = np.array([np.eye(n_features) for _ in range(2)])
    
    assignments = tracker.match_components_to_templates(component_means, component_covars)
    
    # Should assign to closest templates
    assert assignments[0] == 0
    assert assignments[1] == 1


def test_template_tracker_aggregate_probabilities():
    """Test probability aggregation."""
    tracker = WassersteinTemplateTracker(n_templates=3, n_features=5)
    
    # Initialize
    means = np.random.randn(3, 5)
    covars = np.array([np.eye(5) for _ in range(3)])
    tracker.initialize_templates(means, covars)
    
    # Component probabilities and assignments
    component_probs = np.array([0.3, 0.5, 0.2])
    assignments = np.array([0, 1, 0])  # Components 0 and 2 assigned to template 0
    
    template_probs = tracker.aggregate_probabilities(component_probs, assignments)
    
    # Template 0 should have 0.3 + 0.2 = 0.5
    assert np.isclose(template_probs[0], 0.5)
    # Template 1 should have 0.5
    assert np.isclose(template_probs[1], 0.5)
    # Template 2 should have 0
    assert np.isclose(template_probs[2], 0.0)


def test_template_tracker_update_templates():
    """Test template update with exponential smoothing."""
    np.random.seed(42)
    
    tracker = WassersteinTemplateTracker(
        n_templates=2,
        n_features=3,
        smoothing_rate=0.5
    )
    
    # Initialize
    initial_means = np.array([[0, 0, 0], [1, 1, 1]], dtype=float)
    initial_covars = np.array([np.eye(3), np.eye(3)])
    tracker.initialize_templates(initial_means, initial_covars)
    
    # New components
    component_means = np.array([[2, 2, 2]], dtype=float)
    component_covars = np.array([2 * np.eye(3)])
    component_probs = np.array([1.0])
    assignments = np.array([0])  # Assign to template 0
    
    # Update
    tracker.update_templates(component_means, component_covars, component_probs, assignments)
    
    # Template 0 should be updated
    updated_mean = tracker.templates[0]['mean']
    expected_mean = 0.5 * initial_means[0] + 0.5 * component_means[0]
    
    assert np.allclose(updated_mean, expected_mean)
    
    # Template 1 should not be updated (no assignments)
    assert np.allclose(tracker.templates[1]['mean'], initial_means[1])


def test_template_tracker_process_hmm_fit():
    """Test full processing of HMM fit."""
    np.random.seed(42)
    
    tracker = WassersteinTemplateTracker(n_templates=2, n_features=3)
    
    # Initialize
    means = np.random.randn(2, 3)
    covars = np.array([np.eye(3) for _ in range(2)])
    tracker.initialize_templates(means, covars)
    
    # Process new fit
    component_means = np.random.randn(3, 3)
    component_covars = np.array([np.eye(3) for _ in range(3)])
    component_probs = np.array([0.3, 0.5, 0.2])
    
    template_probs, assignments = tracker.process_hmm_fit(
        component_means,
        component_covars,
        component_probs
    )
    
    # Should return template probabilities
    assert len(template_probs) == 2
    assert np.isclose(template_probs.sum(), 1.0)
    
    # Should return assignments
    assert len(assignments) == 3
