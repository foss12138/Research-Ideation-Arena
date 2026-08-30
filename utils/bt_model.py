"""
Bradley-Terry model implementation for pairwise comparison ranking.

This module implements the Bradley-Terry (BT) model with tie support (BT-Davidson variant),
confidence intervals, and statistical significance testing.

References:
- Bradley & Terry (1952): "Rank Analysis of Incomplete Block Designs"
- Davidson (1970): "On Extending the Bradley-Terry Model to Accommodate Ties"
- LMArena/Chatbot Arena implementation
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import optimize, stats
from scipy.linalg import solve


class BradleyTerryModel:
    """
    Bradley-Terry model for pairwise comparison with tie support.

    The model estimates strength parameters (beta) for each model based on
    pairwise comparison outcomes. The probability that model i beats model j is:

        P(i > j) = exp(beta_i) / (exp(beta_i) + exp(beta_j))

    For ties, we use the Davidson extension:
        P(tie) = tie_param * sqrt(P(i > j) * P(j > i))
    """

    def __init__(
        self,
        initial_beta: float = 0.0,
        tie_param: float = 0.1,
        regularization: float = 0.001,
        max_iter: int = 5000,
        tol: float = 1e-5,
    ):
        """
        Initialize Bradley-Terry model.

        Args:
            initial_beta: Initial value for all beta parameters
            tie_param: Tie parameter for Davidson model (0 = no ties)
            regularization: L2 regularization strength (lambda)
            max_iter: Maximum number of iterations for optimization
            tol: Convergence tolerance
        """
        self.initial_beta = initial_beta
        self.tie_param = tie_param
        self.regularization = regularization
        self.max_iter = max_iter
        self.tol = tol

        # Fitted parameters
        self.beta: Optional[np.ndarray] = None
        self.beta_se: Optional[np.ndarray] = None
        self.model_ids: Optional[List[int]] = None
        self.converged: bool = False
        self.iterations: int = 0
        self.log_likelihood: float = 0.0

    def fit(
        self,
        comparisons: List[Tuple[int, int, str, float]],
        model_ids: Optional[List[int]] = None,
    ) -> "BradleyTerryModel":
        """
        Fit the Bradley-Terry model to comparison data.

        Args:
            comparisons: List of (model_a_id, model_b_id, result, weight) tuples
                        result can be "A", "B", "Tie", or "BothBad"
            model_ids: Optional list of model IDs to include (inferred if None)

        Returns:
            self: Fitted model
        """
        # Extract unique model IDs if not provided
        if model_ids is None:
            model_ids_set = set()
            for a, b, _, _ in comparisons:
                model_ids_set.add(a)
                model_ids_set.add(b)
            model_ids = sorted(list(model_ids_set))

        self.model_ids = model_ids
        n_models = len(model_ids)

        # Create model ID to index mapping
        id_to_idx = {model_id: idx for idx, model_id in enumerate(model_ids)}

        # Build comparison matrix
        # win_matrix[i, j] = weighted count of times model i beat model j
        win_matrix = np.zeros((n_models, n_models))
        tie_matrix = np.zeros((n_models, n_models))

        for model_a_id, model_b_id, result, weight in comparisons:
            if model_a_id not in id_to_idx or model_b_id not in id_to_idx:
                continue

            i = id_to_idx[model_a_id]
            j = id_to_idx[model_b_id]

            if result == "A":
                win_matrix[i, j] += weight
            elif result == "B":
                win_matrix[j, i] += weight
            elif result == "Tie":
                tie_matrix[i, j] += weight
                tie_matrix[j, i] += weight
            # BothBad treated as tie
            elif result == "BothBad":
                tie_matrix[i, j] += weight
                tie_matrix[j, i] += weight

        # Initialize beta parameters
        beta = np.full(n_models, self.initial_beta)

        # Use IRLS (Iteratively Reweighted Least Squares) for optimization
        # This is more stable than direct optimization for BT models
        beta = self._fit_irls(beta, win_matrix, tie_matrix)

        # Center the beta values (constraint: sum of beta = 0)
        beta = beta - np.mean(beta)

        self.beta = beta

        # Calculate standard errors using Hessian
        self._calculate_standard_errors(win_matrix, tie_matrix)

        # Calculate log-likelihood
        self.log_likelihood = self._log_likelihood(beta, win_matrix, tie_matrix)

        return self

    def _fit_irls(
        self,
        beta: np.ndarray,
        win_matrix: np.ndarray,
        tie_matrix: np.ndarray,
    ) -> np.ndarray:
        """
        Fit using Iteratively Reweighted Least Squares (IRLS).

        This is the standard algorithm for Bradley-Terry models.
        Uses a more stable formulation with proper constraint handling.
        """
        n_models = len(beta)

        # Center beta initially
        beta = beta - np.mean(beta)

        for iteration in range(self.max_iter):
            beta_old = beta.copy()

            # Build weighted least squares system
            W = np.zeros((n_models, n_models))  # Weight matrix
            z = np.zeros(n_models)  # Response vector

            # Use stable formulation: work with differences to avoid overflow
            for i in range(n_models):
                for j in range(i + 1, n_models):  # Only upper triangle to avoid double counting
                    n_ij = win_matrix[i, j] + win_matrix[j, i]
                    t_ij = tie_matrix[i, j]

                    if n_ij + t_ij == 0:
                        continue

                    # Use beta difference for stability
                    beta_diff = beta[i] - beta[j]
                    # Clip to prevent overflow
                    beta_diff = np.clip(beta_diff, -100, 100)

                    # Probability i beats j using stable formulation
                    # p_ij = 1 / (1 + exp(-(beta_i - beta_j)))
                    if beta_diff > 0:
                        exp_term = np.exp(-beta_diff)
                        p_ij = 1.0 / (1.0 + exp_term)
                    else:
                        exp_term = np.exp(beta_diff)
                        p_ij = exp_term / (1.0 + exp_term)

                    # Weight (Fisher information)
                    w_ij = n_ij * p_ij * (1 - p_ij)

                    # Add tie contribution with simpler formulation
                    if t_ij > 0 and self.tie_param > 0:
                        # Simplified tie model: ties contribute to information but not bias
                        w_ij += t_ij * 0.25  # Ties add to uncertainty

                    # Update weight matrix
                    W[i, i] += w_ij
                    W[j, j] += w_ij
                    W[i, j] -= w_ij
                    W[j, i] -= w_ij

                    # Response (gradient of log-likelihood)
                    obs_i = win_matrix[i, j] + 0.5 * tie_matrix[i, j]
                    exp_i = (n_ij + t_ij) * p_ij
                    z[i] += obs_i - exp_i
                    z[j] += (n_ij + t_ij - obs_i) - (n_ij + t_ij - exp_i)

            # Add L2 regularization to diagonal (this helps convergence)
            W += np.eye(n_models) * self.regularization

            # Solve with sum-to-zero constraint
            # Method: Fix last element to 0, solve for others
            if n_models > 1:
                W_reduced = W[:-1, :-1]
                z_reduced = z[:-1]

                try:
                    # Add small ridge for numerical stability
                    W_reduced += np.eye(n_models - 1) * 1e-8
                    delta_beta_reduced = solve(W_reduced, z_reduced, assume_a='pos')
                    delta_beta = np.concatenate([delta_beta_reduced, [0]])
                except np.linalg.LinAlgError:
                    # Fallback to least squares
                    delta_beta_reduced = np.linalg.lstsq(W_reduced, z_reduced, rcond=None)[0]
                    delta_beta = np.concatenate([delta_beta_reduced, [0]])
            else:
                delta_beta = np.zeros(n_models)

            # Adaptive step size
            step_size = 1.0
            max_change = np.max(np.abs(delta_beta))

            # More aggressive damping
            if max_change > 2.0:
                step_size = 2.0 / max_change
            elif max_change > 1.0:
                step_size = 0.5

            # Update with damping
            beta = beta + step_size * delta_beta

            # Always re-center to maintain constraint
            beta = beta - np.mean(beta)

            # Check convergence
            max_diff = np.max(np.abs(beta - beta_old))

            if max_diff < self.tol:
                self.converged = True
                self.iterations = iteration + 1
                break

            # Safety check: if beta gets too large, scale it down
            max_beta = np.max(np.abs(beta))
            if max_beta > 50:
                beta = beta * (50.0 / max_beta)

        else:
            self.converged = False
            self.iterations = self.max_iter

        return beta

    def _calculate_standard_errors(
        self,
        win_matrix: np.ndarray,
        tie_matrix: np.ndarray,
    ) -> None:
        """Calculate standard errors from the Hessian (observed Fisher information)."""
        if self.beta is None:
            return

        n_models = len(self.beta)

        # Clip beta to prevent overflow
        beta_clipped = np.clip(self.beta, -500, 500)
        exp_beta = np.exp(beta_clipped)

        # Build Hessian (negative second derivative matrix)
        hessian = np.zeros((n_models, n_models))

        for i in range(n_models):
            for j in range(n_models):
                if i == j:
                    continue

                n_ij = win_matrix[i, j] + win_matrix[j, i]
                t_ij = tie_matrix[i, j]

                if n_ij + t_ij == 0:
                    continue

                # Second derivative of log-likelihood
                denom = exp_beta[i] + exp_beta[j]
                p_ij = exp_beta[i] / denom

                h_ij = n_ij * p_ij * (1 - p_ij)

                # Add tie contribution
                if t_ij > 0 and self.tie_param > 0:
                    p_tie = self.tie_param * np.sqrt(p_ij * (1 - p_ij))
                    h_ij += t_ij * p_tie * (1 - p_tie)

                hessian[i, i] += h_ij
                hessian[i, j] -= h_ij

        # Add regularization
        hessian += np.eye(n_models) * self.regularization

        # Invert to get covariance matrix
        # Use constraint by removing last row/column
        try:
            hessian_reduced = hessian[:-1, :-1]
            cov_reduced = np.linalg.inv(hessian_reduced)

            # Pad with zeros for the last parameter
            cov = np.zeros((n_models, n_models))
            cov[:-1, :-1] = cov_reduced

            # Standard errors are sqrt of diagonal
            self.beta_se = np.sqrt(np.diag(cov))
        except np.linalg.LinAlgError:
            # If inversion fails, set SE to NaN
            self.beta_se = np.full(n_models, np.nan)

    def _log_likelihood(
        self,
        beta: np.ndarray,
        win_matrix: np.ndarray,
        tie_matrix: np.ndarray,
    ) -> float:
        """Calculate log-likelihood of the model."""
        log_lik = 0.0

        # Clip beta to prevent overflow
        beta_clipped = np.clip(beta, -500, 500)
        exp_beta = np.exp(beta_clipped)
        n_models = len(beta)

        for i in range(n_models):
            for j in range(i + 1, n_models):
                w_ij = win_matrix[i, j]
                w_ji = win_matrix[j, i]
                t_ij = tie_matrix[i, j]

                if w_ij + w_ji + t_ij == 0:
                    continue

                denom = exp_beta[i] + exp_beta[j]

                # Win contributions
                if w_ij > 0:
                    log_lik += w_ij * (beta[i] - np.log(denom))
                if w_ji > 0:
                    log_lik += w_ji * (beta[j] - np.log(denom))

                # Tie contribution
                if t_ij > 0 and self.tie_param > 0:
                    p_ij = exp_beta[i] / denom
                    p_tie = self.tie_param * np.sqrt(p_ij * (1 - p_ij))
                    log_lik += t_ij * np.log(p_tie + 1e-10)  # Small epsilon for stability

        # Subtract regularization penalty
        log_lik -= 0.5 * self.regularization * np.sum(beta**2)

        return log_lik

    def get_ratings(
        self,
        scale: float = 400.0,
        base: float = 1000.0,
        confidence_level: float = 0.95,
    ) -> Dict[int, Dict[str, float]]:
        """
        Get ratings for all models in an interpretable scale (similar to Elo).

        Args:
            scale: Scaling factor (default 400, similar to Elo)
            base: Base rating (default 1000)
            confidence_level: Confidence level for intervals (default 0.95)

        Returns:
            Dictionary mapping model_id to rating statistics:
                - rating: Scaled rating (beta * scale + base)
                - rating_ci_low: Lower confidence bound
                - rating_ci_high: Upper confidence bound
                - beta: Raw beta coefficient
                - beta_se: Standard error of beta
                - z_score: Z-score (beta / se)
                - p_value: Two-tailed p-value
        """
        if self.beta is None or self.model_ids is None:
            raise ValueError("Model must be fitted before getting ratings")

        z_critical = stats.norm.ppf(1 - (1 - confidence_level) / 2)

        ratings = {}
        for model_id, beta, beta_se in zip(self.model_ids, self.beta, self.beta_se):
            # Convert to Elo-like scale
            rating = beta * scale + base

            # Confidence intervals
            ci_margin = z_critical * beta_se * scale
            rating_ci_low = rating - ci_margin
            rating_ci_high = rating + ci_margin

            # Statistical significance
            z_score = beta / beta_se if beta_se > 0 else 0.0
            p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))

            ratings[model_id] = {
                "rating": float(rating),
                "rating_ci_low": float(rating_ci_low),
                "rating_ci_high": float(rating_ci_high),
                "beta": float(beta),
                "beta_se": float(beta_se),
                "z_score": float(z_score),
                "p_value": float(p_value),
            }

        return ratings

    def predict_win_probability(self, model_a_id: int, model_b_id: int) -> float:
        """
        Predict probability that model A beats model B.

        Args:
            model_a_id: ID of model A
            model_b_id: ID of model B

        Returns:
            Probability that A beats B (0 to 1)
        """
        if self.beta is None or self.model_ids is None:
            raise ValueError("Model must be fitted before making predictions")

        try:
            idx_a = self.model_ids.index(model_a_id)
            idx_b = self.model_ids.index(model_b_id)
        except ValueError:
            raise ValueError("Model ID not found in fitted model")

        # Clip beta to prevent overflow
        beta_a = np.clip(self.beta[idx_a], -500, 500)
        beta_b = np.clip(self.beta[idx_b], -500, 500)

        exp_a = np.exp(beta_a)
        exp_b = np.exp(beta_b)

        return float(exp_a / (exp_a + exp_b))

    def get_model_stats(self) -> Dict[str, Any]:
        """
        Get model statistics.

        Returns:
            Dictionary with model statistics:
                - n_models: Number of models
                - converged: Whether optimization converged
                - iterations: Number of iterations
                - log_likelihood: Log-likelihood value
                - aic: Akaike Information Criterion
                - bic: Bayesian Information Criterion (requires n_observations)
        """
        if self.beta is None:
            raise ValueError("Model must be fitted before getting statistics")

        n_params = len(self.beta) - 1  # One parameter is constrained
        aic = -2 * self.log_likelihood + 2 * n_params

        return {
            "n_models": len(self.beta),
            "converged": self.converged,
            "iterations": self.iterations,
            "log_likelihood": self.log_likelihood,
            "aic": aic,
            "regularization": self.regularization,
            "tie_param": self.tie_param,
        }
