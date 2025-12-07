"""
Mean-Variance Optimization (Markowitz Portfolio Theory)
Modern Portfolio Theory implementation
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple
import logging
from scipy.optimize import minimize
import cvxpy as cp

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MeanVarianceOptimizer:
    """Mean-Variance Portfolio Optimization"""
    
    def __init__(
        self,
        expected_returns: Optional[pd.Series] = None,
        cov_matrix: Optional[pd.DataFrame] = None,
        risk_free_rate: float = 0.02
    ):
        """
        Initialize Mean-Variance Optimizer
        
        Args:
            expected_returns: Expected returns for each asset
            cov_matrix: Covariance matrix of returns
            risk_free_rate: Risk-free rate for Sharpe ratio calculation
        """
        self.expected_returns = expected_returns
        self.cov_matrix = cov_matrix
        self.risk_free_rate = risk_free_rate
        self.weights: Optional[pd.Series] = None
        
    def set_returns_and_cov(
        self,
        returns: pd.DataFrame,
        method: str = 'historical'
    ):
        """
        Calculate expected returns and covariance matrix from historical data
        
        Args:
            returns: Historical returns DataFrame
            method: Method to estimate returns ('historical', 'exponential')
        """
        if method == 'historical':
            self.expected_returns = returns.mean()
        elif method == 'exponential':
            # Exponentially weighted average (more weight on recent data)
            self.expected_returns = returns.ewm(span=60).mean().iloc[-1]
        else:
            raise ValueError("method must be 'historical' or 'exponential'")
        
        # Covariance matrix
        self.cov_matrix = returns.cov()
        
        logger.info(f"Set expected returns and covariance matrix using {method} method")
    
    def max_sharpe_ratio(
        self,
        constraint: str = 'long_only',
        max_weight: Optional[float] = 0.4
    ) -> pd.Series:
        """
        Optimize for maximum Sharpe ratio
        
        Args:
            constraint: Type of constraint ('long_only', 'market_neutral')
            max_weight: Maximum weight per asset (None for no limit, default 0.4 = 40%)
            
        Returns:
            Optimal portfolio weights
        """
        if self.expected_returns is None or self.cov_matrix is None:
            raise ValueError("Expected returns and covariance matrix must be set")
        
        n_assets = len(self.expected_returns)
        
        # Objective: minimize negative Sharpe ratio
        def neg_sharpe(weights):
            portfolio_return = np.dot(weights, self.expected_returns)
            portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
            if portfolio_vol < 1e-8:  # Avoid division by zero
                return 1e10
            return -(portfolio_return - self.risk_free_rate) / portfolio_vol
        
        # Constraints
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        
        # Add maximum weight constraint if specified
        if max_weight is not None:
            for i in range(n_assets):
                constraints.append({'type': 'ineq', 'fun': lambda w, idx=i: max_weight - w[idx]})
        
        # Bounds
        if constraint == 'long_only':
            if max_weight is not None:
                bounds = tuple((0, max_weight) for _ in range(n_assets))
            else:
                bounds = tuple((0, 1) for _ in range(n_assets))
        elif constraint == 'market_neutral':
            if max_weight is not None:
                bounds = tuple((-max_weight, max_weight) for _ in range(n_assets))
            else:
                bounds = tuple((-1, 1) for _ in range(n_assets))
        else:
            raise ValueError("constraint must be 'long_only' or 'market_neutral'")
        
        # Initial guess: equal weights
        initial_weights = np.array([1.0 / n_assets] * n_assets)
        
        # Optimize
        result = minimize(
            neg_sharpe,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )
        
        if not result.success:
            logger.warning(f"Optimization failed: {result.message}")
        
        self.weights = pd.Series(result.x, index=self.expected_returns.index)
        
        # Normalize weights to ensure they sum to 1 (handle numerical precision issues)
        self.weights = self.weights / self.weights.sum()
        
        logger.info("Optimized for maximum Sharpe ratio")
        logger.info(f"Expected Sharpe ratio: {-result.fun:.4f}")
        if max_weight is not None:
            logger.info(f"Maximum weight constraint: {max_weight:.1%}")
            max_allocated = self.weights.max()
            logger.info(f"Largest allocation: {max_allocated:.1%} to {self.weights.idxmax()}")
        
        return self.weights
    
    def min_volatility(
        self,
        target_return: Optional[float] = None,
        constraint: str = 'long_only',
        max_weight: Optional[float] = 0.4
    ) -> pd.Series:
        """
        Optimize for minimum volatility
        
        Args:
            target_return: Target return (if None, finds global minimum variance)
            constraint: Type of constraint ('long_only', 'market_neutral')
            max_weight: Maximum weight per asset (None for no limit, default 0.4 = 40%)
            
        Returns:
            Optimal portfolio weights
        """
        if self.expected_returns is None or self.cov_matrix is None:
            raise ValueError("Expected returns and covariance matrix must be set")
        
        n_assets = len(self.expected_returns)
        
        # Use CVXPY for more stable optimization
        w = cp.Variable(n_assets)
        
        # Objective: minimize variance
        portfolio_variance = cp.quad_form(w, self.cov_matrix.values)
        objective = cp.Minimize(portfolio_variance)
        
        # Constraints
        constraints_list = [cp.sum(w) == 1]
        
        if constraint == 'long_only':
            constraints_list.append(w >= 0)
            if max_weight is not None:
                constraints_list.append(w <= max_weight)
        elif constraint == 'market_neutral':
            if max_weight is not None:
                constraints_list.append(w <= max_weight)
                constraints_list.append(w >= -max_weight)
        
        if target_return is not None:
            constraints_list.append(
                w @ self.expected_returns.values >= target_return
            )
        
        # Solve
        problem = cp.Problem(objective, constraints_list)
        problem.solve()
        
        if problem.status not in ['optimal', 'optimal_inaccurate']:
            logger.warning(f"Optimization status: {problem.status}")
        
        self.weights = pd.Series(w.value, index=self.expected_returns.index)
        
        # Normalize weights to ensure they sum to 1 (handle numerical precision EC issues)
        self.weights = self.weights / self.weights.sum()
        
        logger.info("Optimized for minimum volatility")
        logger.info(f"Portfolio volatility: {np.sqrt(problem.value):.4f}")
        if max_weight is not None:
            logger.info(f"Maximum weight constraint: {max_weight:.1%}")
            max_allocated = self.weights.max()
            logger.info(f"Largest allocation: {max_allocated:.1%} to {self.weights.idxmax()}")
        
        return self.weights
    
    def max_return(
        self,
        target_volatility: float,
        constraint: str = 'long_only'
    ) -> pd.Series:
        """
        Optimize for maximum return given target volatility
        
        Args:
            target_volatility: Maximum allowed volatility
            constraint: Type of constraint ('long_only', 'market_neutral')
            
        Returns:
            Optimal portfolio weights
        """
        if self.expected_returns is None or self.cov_matrix is None:
            raise ValueError("Expected returns and covariance matrix must be set")
        
        n_assets = len(self.expected_returns)
        
        # Use CVXPY
        w = cp.Variable(n_assets)
        
        # Objective: maximize return
        portfolio_return = w @ self.expected_returns.values
        objective = cp.Maximize(portfolio_return)
        
        # Constraints
        portfolio_variance = cp.quad_form(w, self.cov_matrix.values)
        constraints_list = [
            cp.sum(w) == 1,
            portfolio_variance <= target_volatility ** 2
        ]
        
        if constraint == 'long_only':
            constraints_list.append(w >= 0)
        
        # Solve
        problem = cp.Problem(objective, constraints_list)
        problem.solve()
        
        if problem.status not in ['optimal', 'optimal_inaccurate']:
            logger.warning(f"Optimization status: {problem.status}")
        
        self.weights = pd.Series(w.value, index=self.expected_returns.index)
        
        logger.info("Optimized for maximum return")
        logger.info(f"Portfolio return: {problem.value:.4f}")
        
        return self.weights
    
    def efficient_frontier(
        self,
        n_points: int = 100,
        constraint: str = 'long_only'
    ) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Calculate the efficient frontier
        
        Args:
            n_points: Number of points on the frontier
            constraint: Type of constraint ('long_only', 'market_neutral')
            
        Returns:
            Tuple of (returns, volatilities, weights_list)
        """
        if self.expected_returns is None or self.cov_matrix is None:
            raise ValueError("Expected returns and covariance matrix must be set")
        
        # Find min and max returns
        min_ret = self.expected_returns.min()
        max_ret = self.expected_returns.max()
        
        target_returns = np.linspace(min_ret, max_ret, n_points)
        
        returns_list = []
        vols_list = []
        weights_list = []
        
        for target_ret in target_returns:
            try:
                weights = self.min_volatility(target_return=target_ret, constraint=constraint)
                
                port_return = np.dot(weights, self.expected_returns)
                port_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
                
                returns_list.append(port_return)
                vols_list.append(port_vol)
                weights_list.append(weights)
            except:
                continue
        
        logger.info(f"Calculated efficient frontier with {len(returns_list)} points")
        
        return np.array(returns_list), np.array(vols_list), weights_list
    
    def get_portfolio_stats(
        self,
        weights: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """
        Calculate portfolio statistics
        
        Args:
            weights: Portfolio weights (if None, uses self.weights)
            
        Returns:
            Dictionary with portfolio statistics
        """
        if weights is None:
            weights = self.weights
        
        if weights is None:
            raise ValueError("No weights available")
        
        # Calculate statistics
        portfolio_return = np.dot(weights, self.expected_returns)
        portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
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
    
    def diversification_ratio(
        self,
        weights: Optional[pd.Series] = None
    ) -> float:
        """
        Calculate portfolio diversification ratio
        
        Args:
            weights: Portfolio weights (if None, uses self.weights)
            
        Returns:
            Diversification ratio
        """
        if weights is None:
            weights = self.weights
        
        if weights is None:
            raise ValueError("No weights available")
        
        # Weighted average volatility
        individual_vols = np.sqrt(np.diag(self.cov_matrix))
        weighted_vol = np.dot(weights, individual_vols)
        
        # Portfolio volatility
        portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        
        # Diversification ratio
        div_ratio = weighted_vol / portfolio_vol
        
        return div_ratio

