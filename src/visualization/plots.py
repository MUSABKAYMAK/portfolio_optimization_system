"""
Portfolio Visualization Module
Creates plots for portfolio analysis and backtesting results
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, Dict, List
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)


class PortfolioVisualizer:
    """Visualization tools for portfolio analysis"""
    
    def __init__(self, save_dir: Optional[str] = None):
        """
        Initialize Portfolio Visualizer
        
        Args:
            save_dir: Directory to save plots (if None, plots are not saved)
        """
        self.save_dir = save_dir
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    def _save_figure(self, fig, filename: str, format: str = 'png'):
        """Save figure to file"""
        if self.save_dir:
            filepath = Path(self.save_dir) / f"{filename}.{format}"
            if isinstance(fig, go.Figure):
                fig.write_html(str(filepath.with_suffix('.html')))
            else:
                fig.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot to {filepath}")
    
    def plot_cumulative_returns(
        self,
        returns: pd.Series,
        benchmark: Optional[pd.Series] = None,
        title: str = "Cumulative Returns"
    ):
        """
        Plot cumulative returns
        
        Args:
            returns: Daily returns series
            benchmark: Optional benchmark returns series
            title: Plot title
        """
        fig = go.Figure()
        
        # Calculate cumulative returns
        cum_returns = (1 + returns).cumprod()
        
        fig.add_trace(go.Scatter(
            x=cum_returns.index,
            y=cum_returns.values,
            mode='lines',
            name='Strategy',
            line=dict(color='blue', width=2)
        ))
        
        if benchmark is not None:
            cum_benchmark = (1 + benchmark).cumprod()
            fig.add_trace(go.Scatter(
                x=cum_benchmark.index,
                y=cum_benchmark.values,
                mode='lines',
                name='Benchmark',
                line=dict(color='gray', width=2, dash='dash')
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Cumulative Return',
            hovermode='x unified',
            template='plotly_white'
        )
        
        self._save_figure(fig, 'cumulative_returns')
        fig.show()
    
    def plot_drawdown(
        self,
        returns: pd.Series,
        title: str = "Portfolio Drawdown"
    ):
        """
        Plot drawdown over time
        
        Args:
            returns: Daily returns series
            title: Plot title
        """
        # Calculate drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=drawdown.index,
            y=drawdown.values * 100,
            mode='lines',
            fill='tozeroy',
            name='Drawdown',
            line=dict(color='red', width=2)
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Drawdown (%)',
            hovermode='x unified',
            template='plotly_white'
        )
        
        self._save_figure(fig, 'drawdown')
        fig.show()
    
    def plot_weights(
        self,
        weights: pd.DataFrame,
        title: str = "Portfolio Weights Over Time"
    ):
        """
        Plot portfolio weights over time
        
        Args:
            weights: DataFrame with weights over time
            title: Plot title
        """
        fig = go.Figure()
        
        for column in weights.columns:
            fig.add_trace(go.Scatter(
                x=weights.index,
                y=weights[column].values,
                mode='lines',
                name=column,
                stackgroup='one',
                groupnorm='percent'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Weight (%)',
            hovermode='x unified',
            template='plotly_white'
        )
        
        self._save_figure(fig, 'weights_over_time')
        fig.show()
    
    def plot_correlation_matrix(
        self,
        returns: pd.DataFrame,
        title: str = "Asset Correlation Matrix"
    ):
        """
        Plot correlation matrix heatmap
        
        Args:
            returns: Returns DataFrame
            title: Plot title
        """
        corr = returns.corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            corr,
            annot=True,
            fmt='.2f',
            cmap='RdYlGn',
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            cbar_kws={'label': 'Correlation'},
            ax=ax
        )
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        self._save_figure(fig, 'correlation_matrix')
        plt.tight_layout()
        plt.show()
    
    def plot_efficient_frontier(
        self,
        returns: np.ndarray,
        volatilities: np.ndarray,
        sharpe_ratios: Optional[np.ndarray] = None,
        optimal_point: Optional[tuple] = None,
        title: str = "Efficient Frontier"
    ):
        """
        Plot efficient frontier
        
        Args:
            returns: Expected returns for each portfolio
            volatilities: Volatilities for each portfolio
            sharpe_ratios: Optional Sharpe ratios for color coding
            optimal_point: Optional (volatility, return) of optimal portfolio
            title: Plot title
        """
        fig = go.Figure()
        
        # Efficient frontier
        if sharpe_ratios is not None:
            fig.add_trace(go.Scatter(
                x=volatilities * 100,
                y=returns * 100,
                mode='markers',
                marker=dict(
                    size=8,
                    color=sharpe_ratios,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title='Sharpe Ratio')
                ),
                name='Efficient Frontier',
                text=[f'Sharpe: {sr:.2f}' for sr in sharpe_ratios],
                hovertemplate='Vol: %{x:.2f}%<br>Return: %{y:.2f}%<br>%{text}<extra></extra>'
            ))
        else:
            fig.add_trace(go.Scatter(
                x=volatilities * 100,
                y=returns * 100,
                mode='markers',
                marker=dict(size=8, color='blue'),
                name='Efficient Frontier'
            ))
        
        # Optimal point
        if optimal_point is not None:
            fig.add_trace(go.Scatter(
                x=[optimal_point[0] * 100],
                y=[optimal_point[1] * 100],
                mode='markers',
                marker=dict(size=15, color='red', symbol='star'),
                name='Optimal Portfolio'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Volatility (%)',
            yaxis_title='Expected Return (%)',
            hovermode='closest',
            template='plotly_white'
        )
        
        self._save_figure(fig, 'efficient_frontier')
        fig.show()
    
    def plot_rolling_metrics(
        self,
        returns: pd.Series,
        window: int = 252,
        title: str = "Rolling Performance Metrics"
    ):
        """
        Plot rolling Sharpe ratio and volatility
        
        Args:
            returns: Daily returns series
            window: Rolling window size
            title: Plot title
        """
        # Calculate rolling metrics
        rolling_mean = returns.rolling(window).mean() * 252
        rolling_vol = returns.rolling(window).std() * np.sqrt(252)
        rolling_sharpe = rolling_mean / rolling_vol
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Rolling Return', 'Rolling Volatility', 'Rolling Sharpe Ratio'),
            vertical_spacing=0.1
        )
        
        # Rolling return
        fig.add_trace(
            go.Scatter(x=rolling_mean.index, y=rolling_mean.values * 100,
                      mode='lines', name='Return', line=dict(color='blue')),
            row=1, col=1
        )
        
        # Rolling volatility
        fig.add_trace(
            go.Scatter(x=rolling_vol.index, y=rolling_vol.values * 100,
                      mode='lines', name='Volatility', line=dict(color='orange')),
            row=2, col=1
        )
        
        # Rolling Sharpe
        fig.add_trace(
            go.Scatter(x=rolling_sharpe.index, y=rolling_sharpe.values,
                      mode='lines', name='Sharpe', line=dict(color='green')),
            row=3, col=1
        )
        
        fig.update_xaxes(title_text='Date', row=3, col=1)
        fig.update_yaxes(title_text='Return (%)', row=1, col=1)
        fig.update_yaxes(title_text='Volatility (%)', row=2, col=1)
        fig.update_yaxes(title_text='Sharpe Ratio', row=3, col=1)
        
        fig.update_layout(
            title_text=title,
            showlegend=False,
            height=900,
            template='plotly_white'
        )
        
        self._save_figure(fig, 'rolling_metrics')
        fig.show()
    
    def plot_returns_distribution(
        self,
        returns: pd.Series,
        title: str = "Returns Distribution"
    ):
        """
        Plot returns distribution histogram
        
        Args:
            returns: Daily returns series
            title: Plot title
        """
        fig = go.Figure()
        
        # Histogram
        fig.add_trace(go.Histogram(
            x=returns.values * 100,
            nbinsx=50,
            name='Returns',
            marker=dict(color='blue', line=dict(color='black', width=1))
        ))
        
        # Add normal distribution overlay
        mean = returns.mean() * 100
        std = returns.std() * 100
        x_range = np.linspace(returns.min() * 100, returns.max() * 100, 100)
        normal_dist = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_range - mean) / std) ** 2)
        
        # Scale to match histogram
        normal_dist = normal_dist * len(returns) * (returns.max() - returns.min()) / 50 * 100
        
        fig.add_trace(go.Scatter(
            x=x_range,
            y=normal_dist,
            mode='lines',
            name='Normal Distribution',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Daily Return (%)',
            yaxis_title='Frequency',
            template='plotly_white',
            showlegend=True
        )
        
        self._save_figure(fig, 'returns_distribution')
        fig.show()
    
    def plot_feature_importance(
        self,
        feature_importance: pd.Series,
        top_n: int = 20,
        title: str = "Feature Importance"
    ):
        """
        Plot feature importance
        
        Args:
            feature_importance: Series with feature importance scores
            top_n: Number of top features to show
            title: Plot title
        """
        top_features = feature_importance.head(top_n).sort_values()
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=top_features.values,
            y=top_features.index,
            orientation='h',
            marker=dict(color='steelblue')
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Importance',
            yaxis_title='Feature',
            height=600,
            template='plotly_white'
        )
        
        self._save_figure(fig, 'feature_importance')
        fig.show()
    
    def plot_risk_contribution(
        self,
        risk_analysis: pd.DataFrame,
        title: str = "Risk Contribution Analysis"
    ):
        """
        Plot risk contribution breakdown
        
        Args:
            risk_analysis: DataFrame with risk contribution analysis
            title: Plot title
        """
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Portfolio Weights', 'Risk Contribution'),
            specs=[[{'type': 'pie'}, {'type': 'pie'}]]
        )
        
        # Weights pie chart
        fig.add_trace(
            go.Pie(
                labels=risk_analysis.index,
                values=risk_analysis['Weight'].values,
                name='Weights'
            ),
            row=1, col=1
        )
        
        # Risk contribution pie chart
        fig.add_trace(
            go.Pie(
                labels=risk_analysis.index,
                values=risk_analysis['Risk Contribution %'].values,
                name='Risk Contribution'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text=title,
            template='plotly_white'
        )
        
        self._save_figure(fig, 'risk_contribution')
        fig.show()
    
    def plot_backtest_summary(
        self,
        backtest_results: pd.DataFrame,
        benchmark: Optional[pd.Series] = None
    ):
        """
        Create comprehensive backtest summary plot
        
        Args:
            backtest_results: Backtest results DataFrame
            benchmark: Optional benchmark returns
        """
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Cumulative Returns',
                'Drawdown',
                'Daily Returns',
                'Rolling Sharpe Ratio',
                'Monthly Returns Heatmap',
                'Returns Distribution'
            ),
            specs=[
                [{'type': 'scatter'}, {'type': 'scatter'}],
                [{'type': 'scatter'}, {'type': 'scatter'}],
                [{'type': 'heatmap'}, {'type': 'histogram'}]
            ],
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        returns = backtest_results['daily_return']
        
        # 1. Cumulative returns
        cum_returns = (1 + returns).cumprod()
        fig.add_trace(
            go.Scatter(x=cum_returns.index, y=cum_returns.values,
                      mode='lines', name='Strategy', line=dict(color='blue')),
            row=1, col=1
        )
        
        if benchmark is not None:
            cum_benchmark = (1 + benchmark).cumprod()
            fig.add_trace(
                go.Scatter(x=cum_benchmark.index, y=cum_benchmark.values,
                          mode='lines', name='Benchmark', line=dict(color='gray', dash='dash')),
                row=1, col=1
            )
        
        # 2. Drawdown
        running_max = cum_returns.expanding().max()
        drawdown = (cum_returns - running_max) / running_max
        fig.add_trace(
            go.Scatter(x=drawdown.index, y=drawdown.values * 100,
                      mode='lines', fill='tozeroy', name='Drawdown',
                      line=dict(color='red')),
            row=1, col=2
        )
        
        # 3. Daily returns
        fig.add_trace(
            go.Scatter(x=returns.index, y=returns.values * 100,
                      mode='lines', name='Daily Returns', line=dict(color='purple')),
            row=2, col=1
        )
        
        # 4. Rolling Sharpe
        rolling_sharpe = (returns.rolling(252).mean() / returns.rolling(252).std()) * np.sqrt(252)
        fig.add_trace(
            go.Scatter(x=rolling_sharpe.index, y=rolling_sharpe.values,
                      mode='lines', name='Rolling Sharpe', line=dict(color='green')),
            row=2, col=2
        )
        
        # 5. Monthly returns heatmap (convert to monthly)
        monthly_returns = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
        monthly_pivot = monthly_returns.to_frame()
        monthly_pivot['Year'] = monthly_pivot.index.year
        monthly_pivot['Month'] = monthly_pivot.index.month
        monthly_pivot = monthly_pivot.pivot(index='Year', columns='Month', values='daily_return') * 100
        
        fig.add_trace(
            go.Heatmap(
                z=monthly_pivot.values,
                x=monthly_pivot.columns,
                y=monthly_pivot.index,
                colorscale='RdYlGn',
                zmid=0,
                text=monthly_pivot.values,
                texttemplate='%{text:.1f}%',
                name='Monthly Returns'
            ),
            row=3, col=1
        )
        
        # 6. Returns distribution
        fig.add_trace(
            go.Histogram(x=returns.values * 100, nbinsx=50, name='Returns',
                        marker=dict(color='blue')),
            row=3, col=2
        )
        
        fig.update_layout(
            height=1200,
            showlegend=True,
            template='plotly_white',
            title_text='Backtest Summary Dashboard'
        )
        
        self._save_figure(fig, 'backtest_summary')
        fig.show()

