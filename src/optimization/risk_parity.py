"""
Risk Parity Portfolio Optimization
Allocates capital so each asset contributes equally to portfolio risk
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict
import logging
from scipy.optimize import minimize

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RiskParityOptimizer:
    """Risk Parity Portfolio Optimization"""
    
    def __init__(
        self,
        cov_matrix: pd.DataFrame,
        risk_free_rate: float = 0.02
    ):
        """
        Initialize Risk Parity Optimizer
        
        Args:
            cov_matrix: Covariance matrix of returns
            risk_free_rate: Risk-free rate
        """
        self.cov_matrix = cov_matrix
        self.risk_free_rate = risk_free_rate
        self.weights: Optional[pd.Series] = None
        self.risk_contributions: Optional[pd.Series] = None
        
    def calculate_risk_contribution(
        self,
        weights: np.ndarray
    ) -> np.ndarray:
        """
        Calculate risk contribution of each asset
        
        Args:
            weights: Portfolio weights
            
        Returns:
            Risk contribution for each asset
        """
        # Portfolio variance
        portfolio_var = np.dot(weights.T, np.dot(self.cov_matrix, weights))
        portfolio_vol = np.sqrt(portfolio_var)
        
        # Marginal contribution to risk
        marginal_contrib = np.dot(self.cov_matrix, weights)
        
        # Risk contribution: w_i * (dσ/dw_i)
        risk_contrib = weights * marginal_contrib / portfolio_vol
        
        return risk_contrib
    
    def _risk_parity_objective(
        self,
        weights: np.ndarray,
        target_risk: Optional[np.ndarray] = None
    ) -> float:
        """
        Objective function for risk parity optimization
        Minimizes the variance of risk contributions
        
        Args:
            weights: Portfolio weights
            target_risk: Target risk contribution for each asset (if None, assumes equal)
            
        Returns:
            Objective value
        """
        n_assets = len(weights)
        
        if target_risk is None:
            target_risk = np.ones(n_assets) / n_assets
        
        # Calculate actual risk contributions
        risk_contrib = self.calculate_risk_contribution(weights)
        
        # Normalize to sum to 1
        risk_contrib_pct = risk_contrib / risk_contrib.sum()
        
        # Minimize squared difference from target
        return np.sum((risk_contrib_pct - target_risk) ** 2)
    
    def optimize(
        self,
        target_risk: Optional[pd.Series] = None,
        leverage: float = 1.0
    ) -> pd.Series:
        """
        Optimize for risk parity
        
        Args:
            target_risk: Target risk contribution for each asset (default: equal)
            leverage: Portfolio leverage (default: 1.0 for no leverage)
            
        Returns:
            Optimal portfolio weights
        """
        n_assets = len(self.cov_matrix)
        
        # Convert target risk to array if provided
        if target_risk is not None:
            target_risk_array = target_risk.values
        else:
            target_risk_array = None
        
        # Objective function
        def objective(weights):
            return self._risk_parity_objective(weights, target_risk_array)
        
        # Constraints: weights sum to leverage
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - leverage}
        ]
        
        # Bounds: long-only
        bounds = tuple((0, 1) for _ in range(n_assets))
        
        # Initial guess: equal weights
        initial_weights = np.array([leverage / n_assets] * n_assets)
        
        # Optimize
        result = minimize(
            objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )
        
        if not result.success:
            logger.warning(f"Optimization warning: {result.message}")
        
        self.weights = pd.Series(result.x, index=self.cov_matrix.columns)
        
        # Calculate risk contributions
        self.risk_contributions = pd.Series(
            self.calculate_risk_contribution(result.x),
            index=self.cov_matrix.columns
        )
        
        logger.info("Optimized for risk parity")
        logger.info(f"Risk contribution std: {self.risk_contributions.std():.6f}")
        
        return self.weights
    
    def hierarchical_risk_parity(
        self,
        returns: pd.DataFrame
    ) -> pd.Series:
        """
        Hierarchical Risk Parity (HRP) allocation
        Uses hierarchical clustering to build a portfolio
        
        Args:
            returns: Historical returns DataFrame
            
        Returns:
            HRP portfolio weights
        """
        from scipy.cluster.hierarchy import linkage, dendrogram
        from scipy.spatial.distance import squareform
        
        # Calculate correlation matrix
        corr = returns.corr()
        
        # Convert correlation to distance
        dist = np.sqrt((1 - corr) / 2)
        
        # Hierarchical clustering
        link = linkage(squareform(dist.values), method='single')
        
        # Sort assets by hierarchical tree
        sortIx = self._get_quasi_diag(link)
        sortIx = corr.index[sortIx].tolist()
        
        # Recursive bisection
        weights = self._recursive_bisection(returns[sortIx])
        
        self.weights = pd.Series(weights, index=sortIx)
        
        logger.info("Optimized using Hierarchical Risk Parity")
        
        return self.weights
    
    def _get_quasi_diag(self, link: np.ndarray) -> list:
        """
        Get quasi-diagonal ordering from hierarchical tree
        
        Args:
            link: Linkage matrix
            
        Returns:
            Sorted indices
        """
        link = link.astype(int)
        sortIx = pd.Series([link[-1, 0], link[-1, 1]])
        numItems = link[-1, 3]
        
        while sortIx.max() >= numItems:
            sortIx.index = range(0, sortIx.shape[0] * 2, 2)
            df0 = sortIx[sortIx >= numItems]
            i = df0.index
            j = df0.values - numItems
            sortIx[i] = link[j, 0]
            df0 = pd.Series(link[j, 1], index=i + 1)
            sortIx = pd.concat([sortIx, df0])
            sortIx = sortIx.sort_index()
            sortIx.index = range(sortIx.shape[0])
        
        return sortIx.tolist()
    
    def _recursive_bisection(
        self,
        returns: pd.DataFrame,
        weights: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Recursive bisection for HRP
        
        Args:
            returns: Returns DataFrame
            weights: Current weights (None for initial call)
            
        Returns:
            HRP weights
        """
        if weights is None:
            weights = np.ones(len(returns.columns))
        
        if len(returns.columns) == 1:
            return weights
        
        # Split into two clusters
        mid = len(returns.columns) // 2
        left_assets = returns.columns[:mid]
        right_assets = returns.columns[mid:]
        
        # Calculate cluster variances
        left_cov = returns[left_assets].cov()
        right_cov = returns[right_assets].cov()
        
        left_var = self._cluster_variance(left_cov)
        right_var = self._cluster_variance(right_cov)
        
        # Allocate weight inversely proportional to variance
        alpha = 1 - left_var / (left_var + right_var)
        
        # Update weights
        weights[:mid] *= alpha
        weights[mid:] *= (1 - alpha)
        
        # Recursive calls
        if len(left_assets) > 1:
            left_weights = self._recursive_bisection(
                returns[left_assets],
                weights[:mid]
            )
            weights[:mid] = left_weights
        
        if len(right_assets) > 1:
            right_weights = self._recursive_bisection(
                returns[right_assets],
                weights[mid:]
            )
            weights[mid:] = right_weights
        
        return weights
    
    def _cluster_variance(self, cov: pd.DataFrame) -> float:
        """
        Calculate variance of a cluster (inverse-variance weighted)
        
        Args:
            cov: Covariance matrix
            
        Returns:
            Cluster variance
        """
        # Inverse-variance weights
        ivp = 1.0 / np.diag(cov)
        ivp /= ivp.sum()
        
        # Cluster variance
        cluster_var = np.dot(ivp.T, np.dot(cov, ivp))
        
        return cluster_var
    
    def get_portfolio_stats(
        self,
        expected_returns: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """
        Calculate portfolio statistics
        
        Args:
            expected_returns: Expected returns (if available)
            
        Returns:
            Dictionary with portfolio statistics
        """
        if self.weights is None:
            raise ValueError("No weights available. Call optimize() first.")
        
        # Calculate volatility
        portfolio_vol = np.sqrt(np.dot(self.weights.T, np.dot(self.cov_matrix, self.weights)))
        
        stats = {
            'volatility': portfolio_vol,
            'annual_volatility': portfolio_vol * np.sqrt(252)
        }
        
        # Add return-based stats if expected returns provided
        if expected_returns is not None:
            portfolio_return = np.dot(self.weights, expected_returns)
            sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_vol
            
            stats.update({
                'return': portfolio_return,
                'sharpe_ratio': sharpe_ratio,
                'annual_return': portfolio_return * 252,
                'annual_sharpe': sharpe_ratio * np.sqrt(252)
            })
        
        # Risk contribution stats
        if self.risk_contributions is not None:
            risk_pct = self.risk_contributions / self.risk_contributions.sum()
            stats['risk_contrib_std'] = risk_pct.std()
            stats['risk_contrib_max_min_ratio'] = risk_pct.max() / risk_pct.min()
        
        return stats
    
    def get_risk_contribution_analysis(self) -> pd.DataFrame:
        """
        Get detailed risk contribution analysis
        
        Returns:
            DataFrame with risk contribution metrics
        """
        if self.weights is None or self.risk_contributions is None:
            raise ValueError("Optimize portfolio first")
        
        # Calculate percentage risk contributions
        risk_pct = self.risk_contributions / self.risk_contributions.sum()
        
        # Calculate marginal contributions
        marginal_contrib = np.dot(self.cov_matrix, self.weights)
        
        analysis = pd.DataFrame({
            'Weight': self.weights,
            'Risk Contribution': self.risk_contributions,
            'Risk Contribution %': risk_pct * 100,
            'Marginal Contribution': marginal_contrib
        })
        
        analysis = analysis.sort_values('Risk Contribution %', ascending=False)
        
        return analysis

