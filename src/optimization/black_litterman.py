"""
Black-Litterman Portfolio Optimization
Combines market equilibrium with investor views
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BlackLittermanOptimizer:
    """Black-Litterman Portfolio Optimization Model"""
    
    def __init__(
        self,
        cov_matrix: pd.DataFrame,
        risk_aversion: float = 2.5,
        tau: float = 0.05,
        risk_free_rate: float = 0.02
    ):
        """
        Initialize Black-Litterman Optimizer
        
        Args:
            cov_matrix: Covariance matrix of returns
            risk_aversion: Market risk aversion parameter
            tau: Scaling factor for uncertainty in prior
            risk_free_rate: Risk-free rate
        """
        self.cov_matrix = cov_matrix
        self.risk_aversion = risk_aversion
        self.tau = tau
        self.risk_free_rate = risk_free_rate
        
        self.market_caps: Optional[pd.Series] = None
        self.market_weights: Optional[pd.Series] = None
        self.pi: Optional[pd.Series] = None  # Implied equilibrium returns
        self.views: List[Dict] = []
        self.bl_returns: Optional[pd.Series] = None
        self.bl_cov: Optional[pd.DataFrame] = None
        self.weights: Optional[pd.Series] = None
        
    def set_market_caps(self, market_caps: pd.Series):
        """
        Set market capitalizations for assets
        
        Args:
            market_caps: Market capitalizations for each asset
        """
        self.market_caps = market_caps
        self.market_weights = market_caps / market_caps.sum()
        
        logger.info(f"Set market caps for {len(market_caps)} assets")
    
    def calculate_implied_returns(self) -> pd.Series:
        """
        Calculate implied equilibrium returns (Pi)
        Using reverse optimization: Pi = delta * Sigma * w_mkt
        
        Returns:
            Implied equilibrium returns
        """
        if self.market_weights is None:
            raise ValueError("Market weights must be set. Call set_market_caps() first.")
        
        # Implied returns: delta * Sigma * w
        self.pi = pd.Series(
            self.risk_aversion * np.dot(self.cov_matrix, self.market_weights),
            index=self.cov_matrix.index
        )
        
        logger.info("Calculated implied equilibrium returns")
        return self.pi
    
    def add_absolute_view(
        self,
        asset: str,
        return_view: float,
        confidence: float = 0.5
    ):
        """
        Add an absolute view: "Asset X will return Y%"
        
        Args:
            asset: Asset ticker
            return_view: Expected return
            confidence: Confidence in view (0 to 1)
        """
        view = {
            'type': 'absolute',
            'asset': asset,
            'return': return_view,
            'confidence': confidence
        }
        self.views.append(view)
        
        logger.info(f"Added absolute view: {asset} will return {return_view:.4f}")
    
    def add_relative_view(
        self,
        asset1: str,
        asset2: str,
        outperformance: float,
        confidence: float = 0.5
    ):
        """
        Add a relative view: "Asset X will outperform Asset Y by Z%"
        
        Args:
            asset1: First asset ticker
            asset2: Second asset ticker
            outperformance: Expected outperformance of asset1 over asset2
            confidence: Confidence in view (0 to 1)
        """
        view = {
            'type': 'relative',
            'asset1': asset1,
            'asset2': asset2,
            'outperformance': outperformance,
            'confidence': confidence
        }
        self.views.append(view)
        
        logger.info(f"Added relative view: {asset1} will outperform {asset2} by {outperformance:.4f}")
    
    def _construct_view_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Construct P (picking matrix), Q (view returns), and Omega (view uncertainty)
        
        Returns:
            Tuple of (P, Q, Omega)
        """
        n_assets = len(self.cov_matrix)
        n_views = len(self.views)
        
        assets = self.cov_matrix.columns
        asset_to_idx = {asset: i for i, asset in enumerate(assets)}
        
        P = np.zeros((n_views, n_assets))
        Q = np.zeros(n_views)
        omega_diag = np.zeros(n_views)
        
        for i, view in enumerate(self.views):
            if view['type'] == 'absolute':
                # Absolute view: P[i, asset] = 1
                asset_idx = asset_to_idx[view['asset']]
                P[i, asset_idx] = 1.0
                Q[i] = view['return']
                
                # Uncertainty: lower confidence = higher uncertainty
                var = self.cov_matrix.iloc[asset_idx, asset_idx]
                omega_diag[i] = (1 / view['confidence']) * self.tau * var
                
            elif view['type'] == 'relative':
                # Relative view: P[i, asset1] = 1, P[i, asset2] = -1
                asset1_idx = asset_to_idx[view['asset1']]
                asset2_idx = asset_to_idx[view['asset2']]
                P[i, asset1_idx] = 1.0
                P[i, asset2_idx] = -1.0
                Q[i] = view['outperformance']
                
                # Uncertainty for relative view
                var1 = self.cov_matrix.iloc[asset1_idx, asset1_idx]
                var2 = self.cov_matrix.iloc[asset2_idx, asset2_idx]
                covar = self.cov_matrix.iloc[asset1_idx, asset2_idx]
                var_diff = var1 + var2 - 2 * covar
                omega_diag[i] = (1 / view['confidence']) * self.tau * var_diff
        
        Omega = np.diag(omega_diag)
        
        return P, Q, Omega
    
    def calculate_posterior(self) -> Tuple[pd.Series, pd.DataFrame]:
        """
        Calculate Black-Litterman posterior returns and covariance
        
        Returns:
            Tuple of (posterior_returns, posterior_covariance)
        """
        if self.pi is None:
            self.calculate_implied_returns()
        
        if not self.views:
            logger.warning("No views specified. Using implied returns.")
            self.bl_returns = self.pi
            self.bl_cov = self.cov_matrix
            return self.bl_returns, self.bl_cov
        
        # Construct view matrices
        P, Q, Omega = self._construct_view_matrices()
        
        # Black-Litterman formula
        tau_Sigma = self.tau * self.cov_matrix.values
        
        # Posterior covariance
        M = np.linalg.inv(np.linalg.inv(tau_Sigma) + P.T @ np.linalg.inv(Omega) @ P)
        
        # Posterior returns
        posterior_returns = M @ (
            np.linalg.inv(tau_Sigma) @ self.pi.values +
            P.T @ np.linalg.inv(Omega) @ Q
        )
        
        self.bl_returns = pd.Series(posterior_returns, index=self.cov_matrix.columns)
        
        # Full posterior covariance
        self.bl_cov = pd.DataFrame(
            self.cov_matrix.values + M,
            index=self.cov_matrix.index,
            columns=self.cov_matrix.columns
        )
        
        logger.info(f"Calculated Black-Litterman posterior with {len(self.views)} views")
        
        return self.bl_returns, self.bl_cov
    
    def optimize(
        self,
        objective: str = 'max_sharpe',
        constraint: str = 'long_only',
        **kwargs
    ) -> pd.Series:
        """
        Optimize portfolio using Black-Litterman returns
        
        Args:
            objective: Optimization objective ('max_sharpe', 'min_vol')
            constraint: Constraint type ('long_only', 'market_neutral')
            **kwargs: Additional arguments for optimization
            
        Returns:
            Optimal portfolio weights
        """
        if self.bl_returns is None:
            self.calculate_posterior()
        
        # Import here to avoid circular dependency
        from .mean_variance import MeanVarianceOptimizer
        
        # Create optimizer with BL returns and covariance
        mv_optimizer = MeanVarianceOptimizer(
            expected_returns=self.bl_returns,
            cov_matrix=self.bl_cov,
            risk_free_rate=self.risk_free_rate
        )
        
        # Optimize
        # Optimize
        max_weight = kwargs.get('max_weight', None)
        
        if objective == 'max_sharpe':
            self.weights = mv_optimizer.max_sharpe_ratio(
                constraint=constraint,
                max_weight=max_weight
            )
        elif objective == 'min_vol':
            target_return = kwargs.get('target_return', None)
            self.weights = mv_optimizer.min_volatility(
                target_return=target_return,
                constraint=constraint,
                max_weight=max_weight
            )
        else:
            raise ValueError(f"Unknown objective: {objective}")
        
        logger.info(f"Optimized Black-Litterman portfolio ({objective})")
        
        return self.weights
    
    def get_portfolio_stats(self) -> Dict[str, float]:
        """
        Calculate portfolio statistics
        
        Returns:
            Dictionary with portfolio statistics
        """
        if self.weights is None:
            raise ValueError("No weights available. Call optimize() first.")
        
        if self.bl_returns is None:
            self.calculate_posterior()
        
        # Calculate statistics
        portfolio_return = np.dot(self.weights, self.bl_returns)
        portfolio_vol = np.sqrt(np.dot(self.weights.T, np.dot(self.bl_cov, self.weights)))
        sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_vol
        
        # Annualize (assuming daily returns)
        annual_return = portfolio_return * 252
        annual_vol = portfolio_vol * np.sqrt(252)
        annual_sharpe = sharpe_ratio * np.sqrt(252)
        
        stats = {
            'return': portfolio_return,
            'volatility': portfolio_vol,
            'sharpe_ratio': sharpe_ratio,
            'annual_return': annual_return,
            'annual_volatility': annual_vol,
            'annual_sharpe': annual_sharpe
        }
        
        return stats
    
    def compare_returns(self) -> pd.DataFrame:
        """
        Compare implied returns with Black-Litterman returns
        
        Returns:
            DataFrame comparing returns
        """
        if self.pi is None:
            self.calculate_implied_returns()
        
        if self.bl_returns is None:
            self.calculate_posterior()
        
        comparison = pd.DataFrame({
            'Implied Returns': self.pi,
            'BL Returns': self.bl_returns,
            'Difference': self.bl_returns - self.pi
        })
        
        return comparison
    
    def get_view_impact(self) -> pd.DataFrame:
        """
        Analyze the impact of views on portfolio weights
        
        Returns:
            DataFrame with view impact analysis
        """
        # Portfolio without views (using implied returns)
        from .mean_variance import MeanVarianceOptimizer
        
        mv_optimizer = MeanVarianceOptimizer(
            expected_returns=self.pi,
            cov_matrix=self.cov_matrix,
            risk_free_rate=self.risk_free_rate
        )
        
        weights_no_views = mv_optimizer.max_sharpe_ratio(constraint='long_only')
        
        # Portfolio with views
        if self.weights is None:
            self.optimize()
        
        impact = pd.DataFrame({
            'Market Weights': self.market_weights,
            'Weights (No Views)': weights_no_views,
            'Weights (BL)': self.weights,
            'View Impact': self.weights - weights_no_views
        })
        
        return impact

