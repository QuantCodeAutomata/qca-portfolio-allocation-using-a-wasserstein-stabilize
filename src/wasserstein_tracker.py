"""
Wasserstein template tracking module.

Implements the Wasserstein distance-based template tracking system to maintain
persistent regime identities across HMM refits.
"""

import numpy as np
from typing import List, Tuple, Dict
from scipy.linalg import sqrtm


def wasserstein_distance_gaussian(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray
) -> float:
    """
    Compute 2-Wasserstein distance between two Gaussian distributions.
    
    For two Gaussians N(mu1, Sigma1) and N(mu2, Sigma2), the 2-Wasserstein distance is:
    W_2^2 = ||mu1 - mu2||^2 + Tr(Sigma1 + Sigma2 - 2 * (Sigma1^{1/2} * Sigma2 * Sigma1^{1/2})^{1/2})
    
    Parameters
    ----------
    mu1 : np.ndarray
        Mean of first Gaussian (d,)
    sigma1 : np.ndarray
        Covariance of first Gaussian (d, d)
    mu2 : np.ndarray
        Mean of second Gaussian (d,)
    sigma2 : np.ndarray
        Covariance of second Gaussian (d, d)
        
    Returns
    -------
    float
        2-Wasserstein distance
    """
    # Mean difference term
    mean_diff = np.sum((mu1 - mu2) ** 2)
    
    # Covariance term
    # Compute Sigma1^{1/2}
    sigma1_sqrt = sqrtm(sigma1).real
    
    # Compute Sigma1^{1/2} * Sigma2 * Sigma1^{1/2}
    middle = sigma1_sqrt @ sigma2 @ sigma1_sqrt
    
    # Compute (Sigma1^{1/2} * Sigma2 * Sigma1^{1/2})^{1/2}
    middle_sqrt = sqrtm(middle).real
    
    # Trace term
    trace_term = np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(middle_sqrt)
    
    # Total distance (squared)
    w2_squared = mean_diff + trace_term
    
    # Return distance (not squared)
    return np.sqrt(max(0, w2_squared))


class WassersteinTemplateTracker:
    """
    Maintains persistent regime templates using Wasserstein distance matching.
    """
    
    def __init__(
        self,
        n_templates: int,
        n_features: int,
        smoothing_rate: float = 0.1
    ):
        """
        Initialize template tracker.
        
        Parameters
        ----------
        n_templates : int
            Number of persistent templates (G)
        n_features : int
            Dimensionality of feature space
        smoothing_rate : float
            Exponential smoothing rate (eta) for template updates
        """
        self.n_templates = n_templates
        self.n_features = n_features
        self.smoothing_rate = smoothing_rate
        
        # Templates: list of (mu, Sigma) tuples
        self.templates = []
        self.initialized = False
    
    def initialize_templates(
        self,
        initial_means: np.ndarray,
        initial_covars: np.ndarray
    ):
        """
        Initialize templates from an initial HMM fit.
        
        Parameters
        ----------
        initial_means : np.ndarray
            Initial component means (n_templates, n_features)
        initial_covars : np.ndarray
            Initial component covariances (n_templates, n_features, n_features)
        """
        assert len(initial_means) == self.n_templates
        assert len(initial_covars) == self.n_templates
        
        self.templates = []
        for g in range(self.n_templates):
            self.templates.append({
                'mean': initial_means[g].copy(),
                'covar': initial_covars[g].copy()
            })
        
        self.initialized = True
    
    def match_components_to_templates(
        self,
        component_means: np.ndarray,
        component_covars: np.ndarray
    ) -> np.ndarray:
        """
        Match HMM components to templates using Wasserstein distance.
        
        For each component k, finds the closest template g by minimizing
        W_2(N(mu_g, Sigma_g), N(mu_k, Sigma_k)).
        
        Parameters
        ----------
        component_means : np.ndarray
            Component means (K, n_features)
        component_covars : np.ndarray
            Component covariances (K, n_features, n_features)
            
        Returns
        -------
        np.ndarray
            Assignment array of shape (K,) where assignment[k] = g
        """
        if not self.initialized:
            raise ValueError("Templates must be initialized before matching")
        
        K = len(component_means)
        assignments = np.zeros(K, dtype=int)
        
        for k in range(K):
            # Compute distance to each template
            distances = np.zeros(self.n_templates)
            
            for g in range(self.n_templates):
                distances[g] = wasserstein_distance_gaussian(
                    component_means[k],
                    component_covars[k],
                    self.templates[g]['mean'],
                    self.templates[g]['covar']
                )
            
            # Assign to closest template
            assignments[k] = np.argmin(distances)
        
        return assignments
    
    def aggregate_probabilities(
        self,
        component_probs: np.ndarray,
        assignments: np.ndarray
    ) -> np.ndarray:
        """
        Aggregate component probabilities by template.
        
        p_{t,g} = sum_{k: g(k)=g} p_{t,k}
        
        Parameters
        ----------
        component_probs : np.ndarray
            Component probabilities (K,)
        assignments : np.ndarray
            Component-to-template assignments (K,)
            
        Returns
        -------
        np.ndarray
            Template probabilities (G,)
        """
        template_probs = np.zeros(self.n_templates)
        
        for k, g in enumerate(assignments):
            template_probs[g] += component_probs[k]
        
        return template_probs
    
    def update_templates(
        self,
        component_means: np.ndarray,
        component_covars: np.ndarray,
        component_probs: np.ndarray,
        assignments: np.ndarray
    ):
        """
        Update templates using exponential smoothing.
        
        For each template g, computes weighted average of assigned components:
        mu_g_new = (1 - eta) * mu_g_old + eta * weighted_avg(mu_k for k assigned to g)
        
        If no components are assigned to a template, it is not updated.
        
        Parameters
        ----------
        component_means : np.ndarray
            Component means (K, n_features)
        component_covars : np.ndarray
            Component covariances (K, n_features, n_features)
        component_probs : np.ndarray
            Component probabilities (K,)
        assignments : np.ndarray
            Component-to-template assignments (K,)
        """
        for g in range(self.n_templates):
            # Find components assigned to this template
            assigned_indices = np.where(assignments == g)[0]
            
            if len(assigned_indices) == 0:
                # No components assigned, skip update
                continue
            
            # Compute weighted average of assigned components
            assigned_probs = component_probs[assigned_indices]
            total_prob = assigned_probs.sum()
            
            if total_prob > 0:
                weights = assigned_probs / total_prob
                
                # Weighted mean
                new_mean = np.sum(
                    component_means[assigned_indices] * weights[:, np.newaxis],
                    axis=0
                )
                
                # Weighted covariance
                new_covar = np.sum(
                    component_covars[assigned_indices] * weights[:, np.newaxis, np.newaxis],
                    axis=0
                )
                
                # Exponential smoothing update
                self.templates[g]['mean'] = (
                    (1 - self.smoothing_rate) * self.templates[g]['mean'] +
                    self.smoothing_rate * new_mean
                )
                
                self.templates[g]['covar'] = (
                    (1 - self.smoothing_rate) * self.templates[g]['covar'] +
                    self.smoothing_rate * new_covar
                )
    
    def get_template_parameters(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get current template parameters.
        
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (template_means, template_covars)
            template_means: (G, n_features)
            template_covars: (G, n_features, n_features)
        """
        if not self.initialized:
            raise ValueError("Templates must be initialized")
        
        means = np.array([t['mean'] for t in self.templates])
        covars = np.array([t['covar'] for t in self.templates])
        
        return means, covars
    
    def process_hmm_fit(
        self,
        component_means: np.ndarray,
        component_covars: np.ndarray,
        component_probs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Process a new HMM fit: match, aggregate, and update.
        
        Parameters
        ----------
        component_means : np.ndarray
            Component means (K, n_features)
        component_covars : np.ndarray
            Component covariances (K, n_features, n_features)
        component_probs : np.ndarray
            One-step-ahead component probabilities (K,)
            
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (template_probs, assignments)
            template_probs: Aggregated probabilities (G,)
            assignments: Component-to-template mapping (K,)
        """
        # Match components to templates
        assignments = self.match_components_to_templates(
            component_means,
            component_covars
        )
        
        # Aggregate probabilities
        template_probs = self.aggregate_probabilities(
            component_probs,
            assignments
        )
        
        # Update templates
        self.update_templates(
            component_means,
            component_covars,
            component_probs,
            assignments
        )
        
        return template_probs, assignments
