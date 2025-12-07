"""
Backtesting Engine
Evaluates portfolio performance using historical data
"""

import numpy as np
import pandas as pd
from typing import Callable, Dict, Optional, List
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BacktestEngine:
    """Engine for backtesting portfolio strategies"""
    
    def __init__(
        self,
        initial_capital: float = 100000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        rebalance_frequency: str = 'monthly'
    ):
        """
        Initialize Backtest Engine
        
        Args:
            initial_capital: Starting portfolio value
            transaction_cost: Transaction cost as a fraction (e.g., 0.001 = 0.1%)
            slippage: Price slippage as a fraction
            rebalance_frequency: How often to rebalance ('daily', 'weekly', 'monthly', 'quarterly')
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.rebalance_frequency = rebalance_frequency
        
        self.results: Optional[pd.DataFrame] = None
        self.metrics: Optional[Dict] = None
        self.trades: List[Dict] = []
        
    def _get_rebalance_dates(
        self,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        trading_dates: pd.DatetimeIndex
    ) -> List[pd.Timestamp]:
        """
        Get rebalancing dates based on frequency
        
        Args:
            start_date: Start date
            end_date: End date
            trading_dates: Available trading dates
            
        Returns:
            List of rebalancing dates
        """
        rebalance_dates = []
        
        if self.rebalance_frequency == 'daily':
            rebalance_dates = trading_dates.tolist()
        
        elif self.rebalance_frequency == 'weekly':
            # First day of each week
            for date in trading_dates:
                if not rebalance_dates or (date - rebalance_dates[-1]).days >= 7:
                    rebalance_dates.append(date)
        
        elif self.rebalance_frequency == 'monthly':
            # First day of each month
            current_month = None
            for date in trading_dates:
                if current_month != date.month:
                    rebalance_dates.append(date)
                    current_month = date.month
        
        elif self.rebalance_frequency == 'quarterly':
            # First day of each quarter
            current_quarter = None
            for date in trading_dates:
                quarter = (date.month - 1) // 3
                if current_quarter != quarter:
                    rebalance_dates.append(date)
                    current_quarter = quarter
        
        else:
            raise ValueError(f"Unknown rebalance frequency: {self.rebalance_frequency}")
        
        return rebalance_dates
    
    def _calculate_costs(
        self,
        old_weights: pd.Series,
        new_weights: pd.Series,
        portfolio_value: float
    ) -> float:
        """
        Calculate transaction costs and slippage
        
        Args:
            old_weights: Previous portfolio weights
            new_weights: New target weights
            portfolio_value: Current portfolio value
            
        Returns:
            Total transaction cost
        """
        # Calculate turnover
        weight_changes = (new_weights - old_weights).abs()
        turnover = weight_changes.sum()
        
        # Transaction costs
        costs = turnover * portfolio_value * (self.transaction_cost + self.slippage)
        
        return costs
    
    def run(
        self,
        prices: pd.DataFrame,
        weight_function: Callable,
        lookback_window: int = 252,
        **kwargs
    ) -> pd.DataFrame:
        """
        Run backtest
        
        Args:
            prices: DataFrame with historical prices (dates as index, tickers as columns)
            weight_function: Function that takes historical returns and returns portfolio weights
            lookback_window: Number of days to use for calculating weights
            **kwargs: Additional arguments to pass to weight_function
            
        Returns:
            DataFrame with backtest results
        """
        logger.info("Starting backtest...")
        logger.info(f"Initial capital: ${self.initial_capital:,.2f}")
        logger.info(f"Rebalance frequency: {self.rebalance_frequency}")
        
        # Calculate returns
        returns = prices.pct_change()
        
        # Get rebalance dates
        trading_dates = prices.index[lookback_window:]
        rebalance_dates = self._get_rebalance_dates(
            trading_dates[0],
            trading_dates[-1],
            trading_dates
        )
        
        logger.info(f"Number of rebalancing periods: {len(rebalance_dates)}")
        
        # Initialize tracking variables
        portfolio_value = self.initial_capital
        current_weights = pd.Series(0, index=prices.columns)
        
        results_list = []
        
        # Iterate through each trading day
        for i, date in enumerate(trading_dates):
            # Check if we need to rebalance
            if date in rebalance_dates:
                # Get historical returns for weight calculation
                hist_returns = returns.loc[:date].iloc[-lookback_window:]
                
                try:
                    # Calculate new weights
                    new_weights = weight_function(hist_returns, **kwargs)
                    
                    # Ensure weights are a Series with correct index
                    if not isinstance(new_weights, pd.Series):
                        new_weights = pd.Series(new_weights, index=prices.columns)
                    
                    # Normalize weights to sum to 1
                    new_weights = new_weights / new_weights.sum()
                    
                    # Calculate transaction costs
                    costs = self._calculate_costs(current_weights, new_weights, portfolio_value)
                    
                    # Record trade
                    self.trades.append({
                        'date': date,
                        'old_weights': current_weights.copy(),
                        'new_weights': new_weights.copy(),
                        'portfolio_value': portfolio_value,
                        'costs': costs
                    })
                    
                    # Update portfolio value after costs
                    portfolio_value -= costs
                    
                    # Update weights
                    current_weights = new_weights
                    
                except Exception as e:
                    logger.warning(f"Error calculating weights on {date}: {str(e)}")
                    # Keep previous weights
            
            # Calculate daily returns
            if current_weights.sum() > 0:
                daily_return = (current_weights * returns.loc[date]).sum()
                portfolio_value *= (1 + daily_return)
            else:
                daily_return = 0
            
            # Record results
            results_list.append({
                'date': date,
                'portfolio_value': portfolio_value,
                'daily_return': daily_return,
                'weights': current_weights.copy()
            })
        
        # Convert results to DataFrame
        self.results = pd.DataFrame(results_list)
        self.results.set_index('date', inplace=True)
        
        # Calculate cumulative returns
        self.results['cumulative_return'] = (
            self.results['portfolio_value'] / self.initial_capital - 1
        )
        
        logger.info("Backtest completed")
        logger.info(f"Final portfolio value: ${self.results['portfolio_value'].iloc[-1]:,.2f}")
        logger.info(f"Total return: {self.results['cumulative_return'].iloc[-1]:.2%}")
        
        return self.results
    
    def calculate_metrics(self, risk_free_rate: float = 0.02) -> Dict[str, float]:
        """
        Calculate performance metrics
        
        Args:
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Dictionary with performance metrics
        """
        if self.results is None:
            raise ValueError("No backtest results. Run backtest first.")
        
        # Returns
        daily_returns = self.results['daily_return']
        total_return = self.results['cumulative_return'].iloc[-1]
        
        # Annualized return
        n_days = len(self.results)
        n_years = n_days / 252
        annual_return = (1 + total_return) ** (1 / n_years) - 1
        
        # Volatility
        daily_vol = daily_returns.std()
        annual_vol = daily_vol * np.sqrt(252)
        
        # Sharpe ratio
        excess_return = daily_returns.mean() - (risk_free_rate / 252)
        sharpe_ratio = excess_return / daily_vol * np.sqrt(252)
        
        # Sortino ratio (downside deviation)
        downside_returns = daily_returns[daily_returns < 0]
        downside_vol = downside_returns.std()
        sortino_ratio = excess_return / downside_vol * np.sqrt(252) if len(downside_returns) > 0 else 0
        
        # Maximum drawdown
        cumulative = (1 + daily_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Calmar ratio
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # Win rate
        win_rate = (daily_returns > 0).sum() / len(daily_returns)
        
        # Average win/loss
        wins = daily_returns[daily_returns > 0]
        losses = daily_returns[daily_returns < 0]
        avg_win = wins.mean() if len(wins) > 0 else 0
        avg_loss = losses.mean() if len(losses) > 0 else 0
        
        # Profit factor
        profit_factor = abs(wins.sum() / losses.sum()) if losses.sum() != 0 else 0
        
        # Value at Risk (VaR)
        var_95 = np.percentile(daily_returns, 5)
        var_99 = np.percentile(daily_returns, 1)
        
        # Expected Shortfall (CVaR)
        cvar_95 = daily_returns[daily_returns <= var_95].mean()
        cvar_99 = daily_returns[daily_returns <= var_99].mean()
        
        # Calculate total transaction costs
        total_costs = sum(trade['costs'] for trade in self.trades)
        
        self.metrics = {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_vol,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'var_95': var_95,
            'var_99': var_99,
            'cvar_95': cvar_95,
            'cvar_99': cvar_99,
            'total_costs': total_costs,
            'n_trades': len(self.trades)
        }
        
        return self.metrics
    
    def compare_to_benchmark(
        self,
        benchmark_prices: pd.Series,
        risk_free_rate: float = 0.02
    ) -> Dict[str, float]:
        """
        Compare strategy performance to a benchmark
        
        Args:
            benchmark_prices: Benchmark price series
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Dictionary with comparison metrics
        """
        if self.results is None:
            raise ValueError("No backtest results. Run backtest first.")
        
        # Align dates
        common_dates = self.results.index.intersection(benchmark_prices.index)
        
        # Calculate benchmark returns
        benchmark_returns = benchmark_prices.pct_change()
        benchmark_returns = benchmark_returns.loc[common_dates]
        
        # Strategy returns
        strategy_returns = self.results.loc[common_dates, 'daily_return']
        
        # Active returns
        active_returns = strategy_returns - benchmark_returns
        
        # Information ratio
        tracking_error = active_returns.std() * np.sqrt(252)
        information_ratio = (active_returns.mean() * 252) / tracking_error if tracking_error != 0 else 0
        
        # Beta
        covariance = np.cov(strategy_returns, benchmark_returns)[0, 1]
        benchmark_variance = np.var(benchmark_returns)
        beta = covariance / benchmark_variance if benchmark_variance != 0 else 0
        
        # Alpha (Jensen's alpha)
        strategy_annual_return = strategy_returns.mean() * 252
        benchmark_annual_return = benchmark_returns.mean() * 252
        alpha = strategy_annual_return - (risk_free_rate + beta * (benchmark_annual_return - risk_free_rate))
        
        # Correlation
        correlation = np.corrcoef(strategy_returns, benchmark_returns)[0, 1]
        
        # Benchmark metrics
        benchmark_vol = benchmark_returns.std() * np.sqrt(252)
        benchmark_sharpe = (benchmark_annual_return - risk_free_rate) / benchmark_vol
        
        comparison = {
            'alpha': alpha,
            'beta': beta,
            'information_ratio': information_ratio,
            'tracking_error': tracking_error,
            'correlation': correlation,
            'benchmark_return': benchmark_annual_return,
            'benchmark_volatility': benchmark_vol,
            'benchmark_sharpe': benchmark_sharpe,
            'excess_return': strategy_annual_return - benchmark_annual_return
        }
        
        return comparison
    
    def get_drawdown_series(self) -> pd.Series:
        """
        Get drawdown time series
        
        Returns:
            Series with drawdown values
        """
        if self.results is None:
            raise ValueError("No backtest results. Run backtest first.")
        
        cumulative = (1 + self.results['daily_return']).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        
        return drawdown
    
    def get_rolling_sharpe(self, window: int = 252) -> pd.Series:
        """
        Calculate rolling Sharpe ratio
        
        Args:
            window: Rolling window size in days
            
        Returns:
            Series with rolling Sharpe ratio
        """
        if self.results is None:
            raise ValueError("No backtest results. Run backtest first.")
        
        daily_returns = self.results['daily_return']
        
        rolling_mean = daily_returns.rolling(window).mean()
        rolling_std = daily_returns.rolling(window).std()
        
        rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(252)
        
        return rolling_sharpe
    
    def get_weight_history(self) -> pd.DataFrame:
        """
        Get portfolio weight history
        
        Returns:
            DataFrame with weights over time
        """
        if self.results is None:
            raise ValueError("No backtest results. Run backtest first.")
        
        weight_df = pd.DataFrame(
            self.results['weights'].tolist(),
            index=self.results.index
        )
        
        return weight_df
    
    def get_trades(self) -> pd.DataFrame:
        """
        Get detailed trade history
        
        Returns:
            DataFrame with trade details
        """
        if not self.trades:
            return pd.DataFrame()
        
        trades_list = []
        for trade in self.trades:
            # Calculate weight changes
            weight_changes = trade['new_weights'] - trade['old_weights']
            
            # Get significant changes (above threshold)
            significant_changes = weight_changes[weight_changes.abs() > 0.01]  # 1% threshold
            
            # Build trade description
            changes_desc = []
            for ticker, change in significant_changes.items():
                if change > 0:
                    changes_desc.append(f"BUY {ticker} +{change:.1%}")
                else:
                    changes_desc.append(f"SELL {ticker} {change:.1%}")
            
            trades_list.append({
                'date': trade['date'],
                'portfolio_value': trade['portfolio_value'],
                'transaction_cost': trade['costs'],
                'changes': '; '.join(changes_desc) if changes_desc else 'No significant changes',
                'old_weights': trade['old_weights'].to_dict(),
                'new_weights': trade['new_weights'].to_dict()
            })
        
        return pd.DataFrame(trades_list)
    
    def print_summary(self):
        """Print backtest summary"""
        if self.metrics is None:
            self.calculate_metrics()
        
        print("\n" + "="*60)
        print("BACKTEST SUMMARY")
        print("="*60)
        print(f"\nInitial Capital:        ${self.initial_capital:,.2f}")
        print(f"Final Value:            ${self.results['portfolio_value'].iloc[-1]:,.2f}")
        print(f"Total Return:           {self.metrics['total_return']:.2%}")
        print(f"Annual Return:          {self.metrics['annual_return']:.2%}")
        print(f"Annual Volatility:      {self.metrics['annual_volatility']:.2%}")
        print(f"\nSharpe Ratio:           {self.metrics['sharpe_ratio']:.3f}")
        print(f"Sortino Ratio:          {self.metrics['sortino_ratio']:.3f}")
        print(f"Calmar Ratio:           {self.metrics['calmar_ratio']:.3f}")
        print(f"\nMax Drawdown:           {self.metrics['max_drawdown']:.2%}")
        print(f"Win Rate:               {self.metrics['win_rate']:.2%}")
        print(f"Profit Factor:          {self.metrics['profit_factor']:.3f}")
        print(f"\nVaR (95%):              {self.metrics['var_95']:.4f}")
        print(f"CVaR (95%):             {self.metrics['cvar_95']:.4f}")
        print(f"\nNumber of Trades:       {self.metrics['n_trades']}")
        print(f"Total Costs:            ${self.metrics['total_costs']:,.2f}")
        print("="*60 + "\n")
        
        # Print trade details
        if self.trades:
            print("\nTRADE HISTORY")
            print("="*60)
            trades_df = self.get_trades()
            for idx, trade in trades_df.iterrows():
                print(f"\nTrade #{idx + 1} - {trade['date'].strftime('%Y-%m-%d')}")
                print(f"  Portfolio Value: ${trade['portfolio_value']:,.2f}")
                print(f"  Transaction Cost: ${trade['transaction_cost']:,.2f}")
                print(f"  Changes: {trade['changes']}")
            print("="*60 + "\n")

