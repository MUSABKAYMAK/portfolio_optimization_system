"""
Example Usage of Portfolio Optimization System
Demonstrates various use cases and workflows
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.main import PortfolioOptimizer
import pandas as pd


def example_1_basic_workflow():
    """Example 1: Basic workflow with Mean-Variance optimization"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Mean-Variance Portfolio Optimization")
    print("="*70)
    
    # Initialize optimizer
    optimizer = PortfolioOptimizer(
        tickers=['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA'],
        start_date='2020-01-01',
        end_date='2024-01-01'
    )
    
    # Run complete workflow
    results = optimizer.run(
        optimize_method='mean_variance',
        train_models=False,  # Skip ML for faster execution
        backtest=True,
        visualize=False  # Set to True to see plots
    )
    
    print("\n✓ Example 1 completed successfully!")
    return results


def example_2_with_ml_predictions():
    """Example 2: Portfolio optimization with ML predictions"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Portfolio Optimization with ML Predictions")
    print("="*70)
    
    # Initialize optimizer
    optimizer = PortfolioOptimizer(
        tickers=['AAPL', 'MSFT', 'GOOGL'],
        start_date='2021-01-01',
        end_date='2024-01-01'
    )
    
    # Collect data and engineer features
    optimizer.collect_data()
    optimizer.engineer_features()
    
    # Train only Random Forest (faster than LSTM)
    optimizer.train_models(use_lstm=False, use_rf=True, use_ensemble=False)
    
    # Optimize using ML predictions
    weights = optimizer.optimize_portfolio(
        method='mean_variance',
        use_predictions=True,
        objective='max_sharpe'
    )
    
    print("\nOptimal weights with ML predictions:")
    print(weights)
    
    print("\n✓ Example 2 completed successfully!")
    return weights


def example_3_risk_parity():
    """Example 3: Risk Parity optimization"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Risk Parity Portfolio")
    print("="*70)
    
    # Initialize optimizer
    optimizer = PortfolioOptimizer(
        tickers=['SPY', 'TLT', 'GLD', 'VNQ'],  # Multi-asset portfolio
        start_date='2020-01-01',
        end_date='2024-01-01'
    )
    
    # Collect data
    optimizer.collect_data()
    
    # Optimize using Risk Parity
    weights = optimizer.optimize_portfolio(method='risk_parity')
    
    # Get risk contribution analysis
    rp_optimizer = optimizer.optimizers['risk_parity']
    risk_analysis = rp_optimizer.get_risk_contribution_analysis()
    
    print("\nRisk Contribution Analysis:")
    print(risk_analysis)
    
    # Backtest
    optimizer.backtest(method='risk_parity', rebalance_frequency='monthly')
    
    print("\n✓ Example 3 completed successfully!")
    return weights


def example_4_black_litterman():
    """Example 4: Black-Litterman with investor views"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Black-Litterman Portfolio with Views")
    print("="*70)
    
    # Initialize optimizer
    optimizer = PortfolioOptimizer(
        tickers=['AAPL', 'GOOGL', 'MSFT', 'AMZN'],
        start_date='2020-01-01',
        end_date='2024-01-01'
    )
    
    # Collect data
    optimizer.collect_data()
    
    # Define market caps (example values)
    market_caps = pd.Series({
        'AAPL': 3000,  # $3T
        'GOOGL': 1800,  # $1.8T
        'MSFT': 2800,  # $2.8T
        'AMZN': 1500   # $1.5T
    })
    
    # Define investor views
    views = [
        {
            'type': 'absolute',
            'asset': 'AAPL',
            'return': 0.15,  # Expect 15% annual return
            'confidence': 0.7
        },
        {
            'type': 'relative',
            'asset1': 'MSFT',
            'asset2': 'GOOGL',
            'outperformance': 0.05,  # MSFT will outperform GOOGL by 5%
            'confidence': 0.6
        }
    ]
    
    # Optimize with Black-Litterman
    weights = optimizer.optimize_portfolio(
        method='black_litterman',
        market_caps=market_caps,
        views=views
    )
    
    # Compare returns
    bl_optimizer = optimizer.optimizers['black_litterman']
    comparison = bl_optimizer.compare_returns()
    
    print("\nImplied vs Black-Litterman Returns:")
    print(comparison)
    
    print("\n✓ Example 4 completed successfully!")
    return weights


def example_5_compare_strategies():
    """Example 5: Compare multiple optimization strategies"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Compare Multiple Optimization Strategies")
    print("="*70)
    
    # Initialize optimizer
    optimizer = PortfolioOptimizer(
        tickers=['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA'],
        start_date='2020-01-01',
        end_date='2024-01-01'
    )
    
    # Collect data once
    optimizer.collect_data()
    
    strategies = ['mean_variance', 'risk_parity']
    results = {}
    
    for strategy in strategies:
        print(f"\n--- Testing {strategy} ---")
        
        # Optimize
        optimizer.optimize_portfolio(method=strategy)
        
        # Backtest
        backtest_result = optimizer.backtest(
            method=strategy,
            rebalance_frequency='monthly'
        )
        
        results[strategy] = backtest_result['metrics']
    
    # Compare results
    print("\n" + "="*70)
    print("STRATEGY COMPARISON")
    print("="*70)
    
    comparison_df = pd.DataFrame(results).T
    print(comparison_df[['total_return', 'annual_return', 'annual_volatility', 
                         'sharpe_ratio', 'max_drawdown']])
    
    print("\n✓ Example 5 completed successfully!")
    return results


def example_6_efficient_frontier():
    """Example 6: Plot efficient frontier"""
    print("\n" + "="*70)
    print("EXAMPLE 6: Efficient Frontier Visualization")
    print("="*70)
    
    # Initialize optimizer
    optimizer = PortfolioOptimizer(
        tickers=['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'JPM'],
        start_date='2020-01-01',
        end_date='2024-01-01'
    )
    
    # Collect data
    optimizer.collect_data()
    
    # Optimize
    optimizer.optimize_portfolio(method='mean_variance', objective='max_sharpe')
    
    # Get efficient frontier
    mv_optimizer = optimizer.optimizers['mean_variance']
    returns, vols, weights_list = mv_optimizer.efficient_frontier(n_points=50)
    
    # Calculate Sharpe ratios
    sharpe_ratios = (returns - mv_optimizer.risk_free_rate) / vols
    
    # Get optimal portfolio stats
    stats = mv_optimizer.get_portfolio_stats()
    optimal_point = (stats['volatility'], stats['return'])
    
    # Plot
    optimizer.visualizer.plot_efficient_frontier(
        returns, vols, sharpe_ratios, optimal_point
    )
    
    print(f"\nOptimal Portfolio:")
    print(f"  Expected Return: {stats['annual_return']:.2%}")
    print(f"  Volatility: {stats['annual_volatility']:.2%}")
    print(f"  Sharpe Ratio: {stats['annual_sharpe']:.3f}")
    
    print("\n✓ Example 6 completed successfully!")


def example_7_feature_importance():
    """Example 7: Analyze feature importance from ML models"""
    print("\n" + "="*70)
    print("EXAMPLE 7: Feature Importance Analysis")
    print("="*70)
    
    # Initialize optimizer
    optimizer = PortfolioOptimizer(
        tickers=['AAPL', 'MSFT'],
        start_date='2021-01-01',
        end_date='2024-01-01'
    )
    
    # Collect data and train models
    optimizer.collect_data()
    optimizer.engineer_features()
    optimizer.train_models(use_lstm=False, use_rf=True, use_ensemble=False)
    
    # Analyze feature importance for each ticker
    for ticker in optimizer.tickers:
        if f'{ticker}_rf' in optimizer.models:
            rf_model = optimizer.models[f'{ticker}_rf']
            importance = rf_model.get_feature_importance(top_n=10)
            
            print(f"\nTop 10 features for {ticker}:")
            print(importance)
    
    print("\n✓ Example 7 completed successfully!")


def example_8_custom_backtest():
    """Example 8: Custom backtesting with different parameters"""
    print("\n" + "="*70)
    print("EXAMPLE 8: Custom Backtesting")
    print("="*70)
    
    from src.backtesting import BacktestEngine
    
    # Initialize optimizer
    optimizer = PortfolioOptimizer(
        tickers=['AAPL', 'GOOGL', 'MSFT'],
        start_date='2020-01-01',
        end_date='2024-01-01'
    )
    
    # Collect data
    optimizer.collect_data()
    
    # Create custom backtest engine with different parameters
    engine = BacktestEngine(
        initial_capital=50000,
        transaction_cost=0.002,  # 0.2%
        slippage=0.001,          # 0.1%
        rebalance_frequency='weekly'
    )
    
    # Define simple equal-weight strategy
    def equal_weight_strategy(returns, **kwargs):
        n_assets = len(returns.columns)
        return pd.Series(1.0 / n_assets, index=returns.columns)
    
    # Run backtest
    results = engine.run(
        optimizer.prices,
        equal_weight_strategy,
        lookback_window=60
    )
    
    # Calculate metrics
    metrics = engine.calculate_metrics()
    
    # Print summary
    engine.print_summary()
    
    # Get rolling Sharpe
    rolling_sharpe = engine.get_rolling_sharpe(window=252)
    print(f"\nAverage Rolling Sharpe (1Y): {rolling_sharpe.mean():.3f}")
    
    print("\n✓ Example 8 completed successfully!")
    return metrics


def main():
    """Run all examples"""
    print("\n" + "#"*70)
    print("# PORTFOLIO OPTIMIZATION SYSTEM - EXAMPLES")
    print("#"*70)
    
    examples = [
        ("Basic Workflow", example_1_basic_workflow),
        ("ML Predictions", example_2_with_ml_predictions),
        ("Risk Parity", example_3_risk_parity),
        ("Black-Litterman", example_4_black_litterman),
        ("Compare Strategies", example_5_compare_strategies),
        ("Efficient Frontier", example_6_efficient_frontier),
        ("Feature Importance", example_7_feature_importance),
        ("Custom Backtest", example_8_custom_backtest),
    ]
    
    print("\nAvailable examples:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"  {i}. {name}")
    
    print("\nSelect an example to run (1-8), or 'all' to run all examples:")
    print("(Note: Running all examples may take several minutes)")
    
    # For demonstration, run example 1
    print("\nRunning Example 1 (Basic Workflow)...")
    example_1_basic_workflow()
    
    print("\n" + "#"*70)
    print("# To run other examples, call them individually:")
    print("# example_2_with_ml_predictions()")
    print("# example_3_risk_parity()")
    print("# etc.")
    print("#"*70 + "\n")


if __name__ == "__main__":
    main()

