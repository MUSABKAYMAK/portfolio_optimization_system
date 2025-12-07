"""
Main Portfolio Optimizer Application
Integrates all components into a unified workflow
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import logging
import yaml
from pathlib import Path

from .data import DataCollector, FeatureEngineer
from .models import LSTMPredictor, RandomForestPredictor, EnsemblePredictor
from .optimization import MeanVarianceOptimizer, BlackLittermanOptimizer, RiskParityOptimizer
from .backtesting import BacktestEngine
from .visualization import PortfolioVisualizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PortfolioOptimizer:
    """Main portfolio optimization system"""
    
    def __init__(
        self,
        tickers: Optional[List[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        config_path: Optional[str] = None
    ):
        """
        Initialize Portfolio Optimizer
        
        Args:
            tickers: List of stock ticker symbols
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Set parameters
        self.tickers = tickers or self.config['data']['default_tickers']
        self.start_date = start_date or self.config['data']['start_date']
        self.end_date = end_date or self.config['data']['end_date']
        
        # Initialize components
        self.data_collector: Optional[DataCollector] = None
        self.feature_engineer: Optional[FeatureEngineer] = None
        self.models: Dict[str, Any] = {}
        self.optimizers: Dict[str, Any] = {}
        self.backtest_results: Dict[str, Any] = {}
        self.visualizer = PortfolioVisualizer(
            save_dir=self.config['visualization'].get('output_dir')
        )
        
        # Data storage
        self.prices: Optional[pd.DataFrame] = None
        self.returns: Optional[pd.DataFrame] = None
        self.features: Optional[pd.DataFrame] = None
        self.predictions: Dict[str, np.ndarray] = {}
        self.optimal_weights: Dict[str, pd.Series] = {}
        
        logger.info("Portfolio Optimizer initialized")
        logger.info(f"Tickers: {self.tickers}")
        logger.info(f"Period: {self.start_date} to {self.end_date}")
    
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from YAML file"""
        if config_path is None:
            config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Loaded configuration from {config_path}")
        return config
    
    def collect_data(self):
        """Collect stock price data"""
        logger.info("Step 1: Collecting data...")
        
        self.data_collector = DataCollector(
            tickers=self.tickers,
            start_date=self.start_date,
            end_date=self.end_date
        )
        
        # Fetch data
        self.data_collector.fetch_data()
        self.prices = self.data_collector.get_adjusted_close()
        self.returns = self.data_collector.calculate_returns()
        
        # Validate
        self.data_collector.validate_data()
        
        logger.info(f"Collected data: {self.prices.shape[0]} days, {self.prices.shape[1]} assets")
    
    def engineer_features(self):
        """Create features for ML models"""
        logger.info("Step 2: Engineering features...")
        
        if self.prices is None:
            self.collect_data()
        
        # Get volume data
        volume = self.data_collector.get_volume_data()
        
        self.feature_engineer = FeatureEngineer(
            data=self.prices,
            volume=volume
        )
        
        # Generate all features
        self.features = self.feature_engineer.add_all_features()
        
        logger.info(f"Generated features: {self.features.shape}")
    
    def train_models(
        self,
        train_ratio: float = 0.8,
        use_lstm: bool = True,
        use_rf: bool = True,
        use_ensemble: bool = True
    ):
        """
        Train ML models for return prediction
        
        Args:
            train_ratio: Ratio of data to use for training
            use_lstm: Whether to train LSTM model
            use_rf: Whether to train Random Forest model
            use_ensemble: Whether to create ensemble model
        """
        logger.info("Step 3: Training ML models...")
        
        if self.features is None:
            self.engineer_features()
        
        # Prepare data for each ticker
        for ticker in self.tickers:
            logger.info(f"\nTraining models for {ticker}...")
            
            # Get features for this ticker
            ticker_features = self.features[[col for col in self.features.columns if col.startswith(ticker)]]
            
            # Align with returns
            common_idx = ticker_features.index.intersection(self.returns.index)
            X = ticker_features.loc[common_idx]
            y = self.returns.loc[common_idx, ticker]
            
            # Train-test split
            split_idx = int(len(X) * train_ratio)
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
            
            ticker_models = []
            
            # LSTM Model
            if use_lstm:
                logger.info("Training LSTM...")
                lstm_config = self.config['models']['lstm']
                lstm = LSTMPredictor(
                    sequence_length=lstm_config['sequence_length'],
                    units=lstm_config['units'],
                    dropout=lstm_config['dropout'],
                    learning_rate=lstm_config['learning_rate'],
                    epochs=lstm_config['epochs'],
                    batch_size=lstm_config['batch_size']
                )
                lstm.train(X_train, y_train, verbose=0)
                self.models[f'{ticker}_lstm'] = lstm
                ticker_models.append(lstm)
                
                # Evaluate
                metrics = lstm.evaluate(X_test, y_test)
                logger.info(f"LSTM - Directional Accuracy: {metrics['directional_accuracy']:.4f}")
            
            # Random Forest Model
            if use_rf:
                logger.info("Training Random Forest...")
                rf_config = self.config['models']['random_forest']
                rf = RandomForestPredictor(
                    model_type='random_forest',
                    n_estimators=rf_config['n_estimators'],
                    max_depth=rf_config['max_depth'],
                    min_samples_split=rf_config['min_samples_split'],
                    random_state=rf_config['random_state']
                )
                rf.train(X_train, y_train)
                self.models[f'{ticker}_rf'] = rf
                ticker_models.append(rf)
                
                # Evaluate
                metrics = rf.evaluate(X_test, y_test)
                logger.info(f"RF - Directional Accuracy: {metrics['directional_accuracy']:.4f}")
            
            # Ensemble Model
            if use_ensemble and len(ticker_models) > 1:
                logger.info("Creating ensemble...")
                ensemble = EnsemblePredictor(models=ticker_models, method='average')
                self.models[f'{ticker}_ensemble'] = ensemble
                
                # Evaluate
                results = ensemble.evaluate(X_test, y_test)
                logger.info(f"Ensemble - Directional Accuracy: {results['Ensemble']['directional_accuracy']:.4f}")
        
        logger.info("\nModel training completed")
    
    def optimize_portfolio(
        self,
        method: str = 'mean_variance',
        use_predictions: bool = False,
        **kwargs
    ) -> pd.Series:
        """
        Optimize portfolio weights
        
        Args:
            method: Optimization method ('mean_variance', 'black_litterman', 'risk_parity')
            use_predictions: Whether to use ML predictions for expected returns
            **kwargs: Additional arguments for optimizer
            
        Returns:
            Optimal portfolio weights
        """
        logger.info(f"\nStep 4: Optimizing portfolio using {method}...")
        
        if self.returns is None:
            self.collect_data()
        
        # Calculate covariance matrix
        cov_matrix = self.returns.cov()
        
        # Get expected returns
        if use_predictions and self.models:
            logger.info("Using ML predictions for expected returns...")
            expected_returns = self._get_predicted_returns()
        else:
            logger.info("Using historical returns...")
            expected_returns = self.returns.mean()
        
        # Optimize based on method
        # Get constraint
        max_weight = kwargs.get('max_weight', 1.0) # Default to 100% (no constraint)
        
        if method == 'mean_variance':
            optimizer = MeanVarianceOptimizer(
                expected_returns=expected_returns,
                cov_matrix=cov_matrix,
                risk_free_rate=self.config['optimization']['mean_variance']['risk_free_rate']
            )
            
            objective = kwargs.get('objective', 'max_sharpe')
            if objective == 'max_sharpe':
                weights = optimizer.max_sharpe_ratio(constraint='long_only', max_weight=max_weight)
            elif objective == 'min_vol':
                weights = optimizer.min_volatility(constraint='long_only', max_weight=max_weight)
            else:
                raise ValueError(f"Unknown objective: {objective}")
            
            self.optimizers['mean_variance'] = optimizer
        
        elif method == 'black_litterman':
            # ... (market caps logic) ...
            # Need market caps for Black-Litterman
            market_caps = kwargs.get('market_caps')
            if market_caps is None:
                # Try to fetch from data collector
                if self.data_collector:
                    try:
                        market_caps = self.data_collector.get_market_caps()
                    except:
                        logger.warning("Failed to fetch market caps, using equal weights")
                        market_caps = pd.Series(1.0, index=self.tickers)
                else:
                    # Use equal weights as proxy
                    market_caps = pd.Series(1.0, index=self.tickers)
            
            optimizer = BlackLittermanOptimizer(
                cov_matrix=cov_matrix,
                risk_aversion=self.config['optimization']['black_litterman']['risk_aversion'],
                tau=self.config['optimization']['black_litterman']['tau'],
                risk_free_rate=self.config['optimization']['mean_variance']['risk_free_rate']
            )
            optimizer.set_market_caps(market_caps)
            optimizer.calculate_implied_returns()
            
            # Add views if provided
            views = kwargs.get('views', [])
            for view in views:
                if view['type'] == 'absolute':
                    optimizer.add_absolute_view(
                        asset=view['asset'],
                        return_view=view['return'],
                        confidence=view['confidence']
                    )
                elif view['type'] == 'relative':
                    optimizer.add_relative_view(
                        asset1=view['asset1'],
                        asset2=view['asset2'],
                        outperformance=view['outperformance'],
                        confidence=view['confidence']
                    )
            
            weights = optimizer.optimize(objective='max_sharpe', max_weight=max_weight)
            self.optimizers['black_litterman'] = optimizer
        
        elif method == 'risk_parity':
            optimizer = RiskParityOptimizer(
                cov_matrix=cov_matrix,
                risk_free_rate=self.config['optimization']['risk_parity']['risk_free_rate']
            )
            
            use_hrp = kwargs.get('use_hrp', False)
            if use_hrp:
                # HRP naturally distributes risk, hard to enforce max weight directly without iterative pruning
                weights = optimizer.hierarchical_risk_parity(self.returns)
            else:
                # Assuming Risk Parity usually targets equal risk, not max weight, but standard optimization could support it.
                # The current RiskParityOptimizer.optimize doesn't seem to take max_weight in this codebase based on previous view.
                # Checking signature... it takes leverage.
                # Let's keep it simple for now as passing kwargs might not work.
                weights = optimizer.optimize()
            
            self.optimizers['risk_parity'] = optimizer
        
        else:
            raise ValueError(f"Unknown optimization method: {method}")
        
        self.optimal_weights[method] = weights
        
        logger.info(f"\nOptimal weights ({method}):")
        for ticker, weight in weights.items():
            logger.info(f"  {ticker}: {weight:.4f}")
        
        return weights
    
    def _get_predicted_returns(self) -> pd.Series:
        """Get predicted returns from ML models"""
        predicted_returns = {}
        
        for ticker in self.tickers:
            # Use ensemble if available, otherwise use any available model
            if f'{ticker}_ensemble' in self.models:
                model = self.models[f'{ticker}_ensemble']
            elif f'{ticker}_rf' in self.models:
                model = self.models[f'{ticker}_rf']
            elif f'{ticker}_lstm' in self.models:
                model = self.models[f'{ticker}_lstm']
            else:
                continue
            
            # Get features
            ticker_features = self.features[[col for col in self.features.columns if col.startswith(ticker)]]
            
            # Predict
            predictions = model.predict(ticker_features.tail(60))  # Use last 60 days
            predicted_returns[ticker] = predictions.mean()
        
        return pd.Series(predicted_returns)
    
    def backtest(
        self,
        method: str = 'mean_variance',
        rebalance_frequency: str = 'monthly',
        **kwargs
    ) -> Dict:
        """
        Backtest the portfolio strategy
        
        Args:
            method: Optimization method to backtest
            rebalance_frequency: Rebalancing frequency
            **kwargs: Additional arguments
            
        Returns:
            Backtest results and metrics
        """
        logger.info(f"\nStep 5: Backtesting {method} strategy...")
        
        if self.prices is None:
            self.collect_data()
        
        # Initialize backtest engine
        backtest_config = self.config['backtesting']
        engine = BacktestEngine(
            initial_capital=backtest_config['initial_capital'],
            transaction_cost=backtest_config['transaction_cost'],
            slippage=backtest_config['slippage'],
            rebalance_frequency=rebalance_frequency
        )
        
        # Define weight function
        def weight_function(returns, **kwargs):
            cov = returns.cov()
            exp_ret = returns.mean()
            
            if method == 'mean_variance':
                opt = MeanVarianceOptimizer(exp_ret, cov)
                max_w = kwargs.get('max_weight', 1.0)
                return opt.max_sharpe_ratio(constraint='long_only', max_weight=max_w)
            elif method == 'risk_parity':
                opt = RiskParityOptimizer(cov)
                return opt.optimize()
            else:
                # Equal weights as fallback
                return pd.Series(1.0 / len(returns.columns), index=returns.columns)
        
        # Run backtest
        results = engine.run(self.prices, weight_function, lookback_window=252)
        
        # Calculate metrics
        metrics = engine.calculate_metrics()
        
        # Store results
        self.backtest_results[method] = {
            'results': results,
            'metrics': metrics,
            'engine': engine
        }
        
        # Print summary
        engine.print_summary()
        
        return self.backtest_results[method]
    
    def visualize(
        self,
        plot_types: Optional[List[str]] = None
    ):
        """
        Create visualizations
        
        Args:
            plot_types: List of plot types to create
        """
        logger.info("\nStep 6: Creating visualizations...")
        
        if plot_types is None:
            plot_types = self.config['visualization'].get('plot_types', ['cumulative_returns'])
        
        for plot_type in plot_types:
            try:
                if plot_type == 'cumulative_returns' and self.backtest_results:
                    method = list(self.backtest_results.keys())[0]
                    returns = self.backtest_results[method]['results']['daily_return']
                    self.visualizer.plot_cumulative_returns(returns)
                
                elif plot_type == 'drawdown' and self.backtest_results:
                    method = list(self.backtest_results.keys())[0]
                    returns = self.backtest_results[method]['results']['daily_return']
                    self.visualizer.plot_drawdown(returns)
                
                elif plot_type == 'weights' and self.backtest_results:
                    method = list(self.backtest_results.keys())[0]
                    engine = self.backtest_results[method]['engine']
                    weights = engine.get_weight_history()
                    self.visualizer.plot_weights(weights)
                
                elif plot_type == 'correlation_matrix' and self.returns is not None:
                    self.visualizer.plot_correlation_matrix(self.returns)
                
                elif plot_type == 'efficient_frontier' and 'mean_variance' in self.optimizers:
                    optimizer = self.optimizers['mean_variance']
                    returns, vols, _ = optimizer.efficient_frontier(n_points=100)
                    sharpe_ratios = (returns - optimizer.risk_free_rate) / vols
                    
                    # Find optimal point
                    stats = optimizer.get_portfolio_stats()
                    optimal_point = (stats['volatility'], stats['return'])
                    
                    self.visualizer.plot_efficient_frontier(
                        returns, vols, sharpe_ratios, optimal_point
                    )
                
                elif plot_type == 'returns_distribution' and self.backtest_results:
                    method = list(self.backtest_results.keys())[0]
                    returns = self.backtest_results[method]['results']['daily_return']
                    self.visualizer.plot_returns_distribution(returns)
                
            except Exception as e:
                logger.error(f"Error creating {plot_type} plot: {str(e)}")
    
    def run(
        self,
        optimize_method: str = 'mean_variance',
        train_models: bool = True,
        backtest: bool = True,
        visualize: bool = True
    ) -> Dict:
        """
        Run complete portfolio optimization workflow
        
        Args:
            optimize_method: Optimization method to use
            train_models: Whether to train ML models
            backtest: Whether to run backtesting
            visualize: Whether to create visualizations
            
        Returns:
            Dictionary with all results
        """
        logger.info("\n" + "="*60)
        logger.info("PORTFOLIO OPTIMIZATION WORKFLOW")
        logger.info("="*60)
        
        # Step 1: Collect data
        self.collect_data()
        
        # Step 2 & 3: Engineer features and train models (if requested)
        if train_models:
            self.engineer_features()
            self.train_models()
        
        # Step 4: Optimize portfolio
        self.optimize_portfolio(method=optimize_method, use_predictions=train_models)
        
        # Step 5: Backtest (if requested)
        if backtest:
            self.backtest(method=optimize_method)
        
        # Step 6: Visualize (if requested)
        if visualize:
            self.visualize()
        
        # Compile results
        results = {
            'tickers': self.tickers,
            'optimal_weights': self.optimal_weights.get(optimize_method),
            'backtest_metrics': self.backtest_results.get(optimize_method, {}).get('metrics'),
            'models': list(self.models.keys()) if self.models else []
        }
        
        logger.info("\n" + "="*60)
        logger.info("WORKFLOW COMPLETED")
        logger.info("="*60 + "\n")
        
        return results

