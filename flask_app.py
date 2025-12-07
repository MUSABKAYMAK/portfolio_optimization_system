"""
Portfolio Optimization Flask Web Application
Professional web app with REST API
"""

from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
from datetime import datetime
import json
import io
import base64
from threading import Thread
import traceback

from src.main import PortfolioOptimizer
from stock_database import STOCK_DATABASE

app = Flask(__name__)
CORS(app)

# Store optimizer instances (in production, use Redis or database)
optimizers = {}

# Configuration
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/learn')
def learn():
    """Learn page"""
    return render_template('learn.html')

@app.route('/experiments')
def experiments():
    """Experiments and validation page"""
    return render_template('experiments.html')

@app.route('/about')
def about():
    """About and how-to guide page"""
    return render_template('about.html')


# Stock database is imported from stock_database.py
# This provides comprehensive coverage of major public companies

@app.route('/api/stocks', methods=['GET'])
def get_stocks():
    """Get comprehensive stock database"""
    return jsonify(STOCK_DATABASE)

@app.route('/api/presets', methods=['GET'])
def get_presets():
    """Get preset portfolios"""
    presets = {
        "Tech Giants": ["AAPL", "GOOGL", "MSFT", "AMZN", "META"],
        "Mag 7": ["AAPL", "GOOGL", "MSFT", "AMZN", "NVDA", "TSLA", "META"],
        "Diversified": ["SPY", "TLT", "GLD", "VNQ", "IEF"],
        "Financial": ["JPM", "BAC", "WFC", "GS", "MS"],
        "Healthcare": ["JNJ", "UNH", "PFE", "ABBV", "TMO"],
        "Energy": ["XOM", "CVX", "COP", "SLB", "EOG"],
        "Consumer": ["WMT", "HD", "MCD", "NKE", "SBUX"]
    }
    return jsonify(presets)


@app.route('/api/optimize', methods=['POST'])
def optimize_portfolio():
    """Optimize portfolio"""
    try:
        data = request.get_json()
        
        # Extract parameters
        tickers = data.get('tickers', [])
        start_date = data.get('start_date')
        end_date = data.get('end_date')
        method = data.get('method', 'mean_variance')
        use_ml = data.get('use_ml', False)
        objective = data.get('objective', 'max_sharpe')
        
        # Advanced parameters
        views = data.get('views', []) # For Black-Litterman
        use_hrp = data.get('use_hrp', False) # For Risk Parity
        risk_aversion = data.get('risk_aversion', 2.5) # For Black-Litterman
        max_position_weight = float(data.get('max_position_weight', 1.0)) # Max allocation per asset
        
        # Validate inputs
        if not tickers:
            return jsonify({'error': 'No tickers provided'}), 400
        
        if not start_date or not end_date:
            return jsonify({'error': 'Invalid date range'}), 400
        
        # Create optimizer
        session_id = f"{datetime.now().timestamp()}"
        optimizer = PortfolioOptimizer(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date
        )
        
        # Collect data
        optimizer.collect_data()
        
        # Optional: Train ML models
        if use_ml:
            optimizer.engineer_features()
            optimizer.train_models(use_lstm=False, use_rf=True, use_ensemble=False)
        
        # Optimize
        weights = optimizer.optimize_portfolio(
            method=method,
            use_predictions=use_ml,
            objective=objective if method == 'mean_variance' else 'max_sharpe',
            views=views, # Pass views to BL
            use_hrp=use_hrp, # Pass HRP flag
            risk_aversion=risk_aversion,
            max_weight=max_position_weight # Pass max weight constraint
        )
        
        # Get statistics
        opt_obj = optimizer.optimizers.get(method)
        stats = {}
        if opt_obj and hasattr(opt_obj, 'get_portfolio_stats'):
            # For Risk Parity, we need to pass expected returns to get return statistics
            if method == 'risk_parity':
                # Use historical mean returns or ML predictions if available
                if use_ml and optimizer.models:
                    # Try to get predicted returns
                    try:
                        expected_returns = optimizer._get_predicted_returns()
                    except:
                        expected_returns = optimizer.returns.mean()
                else:
                    expected_returns = optimizer.returns.mean()
                stats = opt_obj.get_portfolio_stats(expected_returns=expected_returns)
            else:
                stats = opt_obj.get_portfolio_stats()
        
        # Store optimizer for later use
        optimizers[session_id] = optimizer
        
        # Prepare response
        response = {
            'session_id': session_id,
            'weights': weights.to_dict(),
            'statistics': {
                'expected_return': float(stats.get('annual_return', 0)),
                'volatility': float(stats.get('annual_volatility', 0)),
                'sharpe_ratio': float(stats.get('annual_sharpe', 0)),
                'daily_return': float(stats.get('return', 0)),
                'daily_volatility': float(stats.get('volatility', 0))
            },
            'tickers': tickers,
            'method': method
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


@app.route('/api/backtest', methods=['POST'])
def run_backtest():
    """Run backtest"""
    try:
        data = request.get_json()
        
        session_id = data.get('session_id')
        method = data.get('method', 'mean_variance')
        rebalance_freq = data.get('rebalance_frequency', 'monthly')
        
        if session_id not in optimizers:
            return jsonify({'error': 'Session not found. Run optimization first.'}), 404
        
        optimizer = optimizers[session_id]
        
        # Run backtest
        backtest_result = optimizer.backtest(
            method=method,
            rebalance_frequency=rebalance_freq
        )
        
        metrics = backtest_result['metrics']
        results_df = backtest_result['results']
        
        # Calculate cumulative returns
        cum_returns = (1 + results_df['daily_return']).cumprod()
        
        # Calculate drawdown
        running_max = cum_returns.expanding().max()
        drawdown = (cum_returns - running_max) / running_max
        
        # Get trade details
        trades_df = optimizer.backtest_results[method]['engine'].get_trades()
        trades_list = []
        if not trades_df.empty:
            for idx, trade in trades_df.iterrows():
                trades_list.append({
                    'trade_number': int(idx + 1),
                    'date': trade['date'].strftime('%Y-%m-%d'),
                    'portfolio_value': float(trade['portfolio_value']),
                    'transaction_cost': float(trade['transaction_cost']),
                    'changes': trade['changes'],
                    'old_weights': {k: float(v) for k, v in trade['old_weights'].items()},
                    'new_weights': {k: float(v) for k, v in trade['new_weights'].items()}
                })
        
        # Prepare response
        response = {
            'metrics': {
                'total_return': float(metrics['total_return']),
                'annual_return': float(metrics['annual_return']),
                'annual_volatility': float(metrics['annual_volatility']),
                'sharpe_ratio': float(metrics['sharpe_ratio']),
                'sortino_ratio': float(metrics['sortino_ratio']),
                'calmar_ratio': float(metrics['calmar_ratio']),
                'max_drawdown': float(metrics['max_drawdown']),
                'win_rate': float(metrics['win_rate']),
                'profit_factor': float(metrics['profit_factor']),
                'var_95': float(metrics['var_95']),
                'cvar_95': float(metrics['cvar_95']),
                'n_trades': int(metrics['n_trades']),
                'total_costs': float(metrics['total_costs'])
            },
            'timeseries': {
                'dates': results_df.index.strftime('%Y-%m-%d').tolist(),
                'cumulative_returns': cum_returns.tolist(),
                'drawdown': drawdown.tolist(),
                'portfolio_value': results_df['portfolio_value'].tolist(),
                'daily_returns': results_df['daily_return'].tolist()
            },
            'trades': trades_list
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


@app.route('/api/historical-data', methods=['POST'])
def get_historical_data():
    """Get historical price data"""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        
        if session_id not in optimizers:
            return jsonify({'error': 'Session not found'}), 404
        
        optimizer = optimizers[session_id]
        prices = optimizer.prices
        returns = optimizer.returns
        
        # Normalize prices to base 100
        normalized_prices = {}
        for col in prices.columns:
            normalized = (prices[col] / prices[col].iloc[0] * 100).tolist()
            normalized_prices[col] = normalized
        
        # Correlation matrix
        corr = returns.corr()
        
        response = {
            'dates': prices.index.strftime('%Y-%m-%d').tolist(),
            'prices': normalized_prices,
            'correlation': corr.to_dict()
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/analysis', methods=['POST'])
def get_analysis():
    """Get advanced analysis"""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        analysis_type = data.get('type', 'returns_distribution')
        
        if session_id not in optimizers:
            return jsonify({'error': 'Session not found'}), 404
        
        optimizer = optimizers[session_id]
        returns = optimizer.returns
        
        response = {}
        
        if analysis_type == 'returns_distribution':
            # Calculate distribution for each ticker
            distributions = {}
            for ticker in returns.columns:
                hist, bins = np.histogram(returns[ticker] * 100, bins=50)
                distributions[ticker] = {
                    'hist': hist.tolist(),
                    'bins': bins.tolist(),
                    'mean': float(returns[ticker].mean() * 100),
                    'std': float(returns[ticker].std() * 100)
                }
            response['distributions'] = distributions
        
        elif analysis_type == 'rolling_metrics':
            window = data.get('window', 60)
            
            # Calculate for portfolio (if weights available)
            method = data.get('method', 'mean_variance')
            if method in optimizer.optimal_weights:
                weights = optimizer.optimal_weights[method]
                portfolio_returns = (returns * weights).sum(axis=1)
                
                rolling_return = (portfolio_returns.rolling(window).mean() * 252).tolist()
                rolling_vol = (portfolio_returns.rolling(window).std() * np.sqrt(252)).tolist()
                rolling_sharpe = (np.array(rolling_return) / np.array(rolling_vol)).tolist()
                
                response['rolling_metrics'] = {
                    'dates': returns.index.strftime('%Y-%m-%d').tolist(),
                    'rolling_return': rolling_return,
                    'rolling_volatility': rolling_vol,
                    'rolling_sharpe': rolling_sharpe
                }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/export', methods=['POST'])
def export_weights():
    """Export portfolio weights as CSV"""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        method = data.get('method', 'mean_variance')
        initial_capital = data.get('initial_capital', 100000)
        
        if session_id not in optimizers:
            return jsonify({'error': 'Session not found'}), 404
        
        optimizer = optimizers[session_id]
        
        if method not in optimizer.optimal_weights:
            return jsonify({'error': 'Weights not found'}), 404
        
        weights = optimizer.optimal_weights[method]
        
        # Create DataFrame
        df = pd.DataFrame({
            'Ticker': weights.index,
            'Weight': weights.values,
            'Percentage': weights.values * 100,
            'Amount': weights.values * initial_capital
        })
        
        # Convert to CSV
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        
        return jsonify({
            'csv': output.getvalue(),
            'filename': f'portfolio_weights_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/experiment', methods=['POST'])
def run_experiment():
    """Run validation experiment"""
    try:
        data = request.get_json()
        
        tickers = data.get('tickers', [])
        train_start = data.get('train_start_date')
        train_end = data.get('train_end_date')
        test_start = data.get('test_start_date')
        test_end = data.get('test_end_date')
        ml_model = data.get('ml_model', 'random_forest')
        opt_strategy = data.get('opt_strategy', 'mean_variance')
        
        if not tickers:
            return jsonify({'error': 'No tickers provided'}), 400
        
        if not all([train_start, train_end, test_start, test_end]):
            return jsonify({'error': 'All date ranges required'}), 400
        
        # Get full data range
        full_start = min(train_start, test_start)
        full_end = max(train_end, test_end)
        
        # Create optimizer for full period
        optimizer = PortfolioOptimizer(
            tickers=tickers,
            start_date=full_start,
            end_date=full_end
        )
        optimizer.collect_data()
        
        if optimizer.prices is None or len(optimizer.prices) == 0:
            return jsonify({'error': 'No data available for selected tickers'}), 400
        
        # Split data
        train_prices = optimizer.prices[(optimizer.prices.index >= train_start) & (optimizer.prices.index <= train_end)]
        test_prices = optimizer.prices[(optimizer.prices.index >= test_start) & (optimizer.prices.index <= test_end)]
        
        if len(train_prices) == 0 or len(test_prices) == 0:
            return jsonify({'error': 'Insufficient data for selected periods'}), 400
        
        # Train models on training data
        train_optimizer = PortfolioOptimizer(
            tickers=tickers,
            start_date=train_start,
            end_date=train_end
        )
        train_optimizer.collect_data()
        train_optimizer.engineer_features()
        
        # Train selected model (currently only RF and ensemble are supported)
        use_rf = ml_model in ['random_forest', 'ensemble', 'xgboost', 'lightgbm']  # Use RF as fallback
        use_ensemble = ml_model == 'ensemble'
        
        train_optimizer.train_models(
            use_lstm=False,
            use_rf=use_rf,
            use_ensemble=use_ensemble
        )
        
        # Get actual returns for test period
        test_returns = test_prices.pct_change().dropna()
        actual_returns = test_returns.mean() * 252  # Annualized
        
        # Engineer features for full period
        optimizer.engineer_features()
        
        # Make predictions
        predicted_returns = {}
        prediction_errors = {}
        asset_details = []
        
        for ticker in tickers:
            try:
                # Get model (use RF for xgboost/lightgbm as they're not yet implemented)
                model = None
                if f'{ticker}_ensemble' in train_optimizer.models and use_ensemble:
                    model = train_optimizer.models[f'{ticker}_ensemble']
                elif f'{ticker}_rf' in train_optimizer.models and use_rf:
                    model = train_optimizer.models[f'{ticker}_rf']
                
                # Get features for test period
                ticker_features = optimizer.features[[col for col in optimizer.features.columns 
                                                     if col.startswith(ticker)]]
                test_features = ticker_features[(ticker_features.index >= test_start) & 
                                                (ticker_features.index <= test_end)]
                
                if model and len(test_features) > 0:
                    predictions = model.predict(test_features)
                    predicted_return = np.mean(predictions) * 252
                else:
                    # Fallback to historical mean
                    train_returns = train_prices[ticker].pct_change().dropna()
                    predicted_return = train_returns.mean() * 252
                
                predicted_returns[ticker] = predicted_return
                
                if ticker in actual_returns.index:
                    actual_return = actual_returns[ticker]
                    error = abs(predicted_return - actual_return)
                    error_pct = (error / abs(actual_return) * 100) if actual_return != 0 else 0
                    prediction_errors[ticker] = error
                    
                    asset_details.append({
                        'ticker': ticker,
                        'predicted': float(predicted_return),
                        'actual': float(actual_return),
                        'error': float(error),
                        'error_pct': float(error_pct)
                    })
                    
            except Exception as e:
                # Fallback
                train_returns = train_prices[ticker].pct_change().dropna()
                predicted_returns[ticker] = train_returns.mean() * 252
                if ticker in actual_returns.index:
                    actual_return = actual_returns[ticker]
                    error = abs(predicted_returns[ticker] - actual_return)
                    prediction_errors[ticker] = error
                    asset_details.append({
                        'ticker': ticker,
                        'predicted': float(predicted_returns[ticker]),
                        'actual': float(actual_return),
                        'error': float(error),
                        'error_pct': float((error / abs(actual_return) * 100) if actual_return != 0 else 0)
                    })
        
        # Portfolio-level metrics
        equal_weights = pd.Series(1.0 / len(tickers), index=tickers)
        predicted_portfolio_return = sum(predicted_returns.get(t, 0) * equal_weights.get(t, 0) for t in tickers)
        actual_portfolio_return = sum(actual_returns.get(t, 0) * equal_weights.get(t, 0) for t in tickers)
        
        portfolio_error = abs(predicted_portfolio_return - actual_portfolio_return)
        portfolio_error_pct = (portfolio_error / abs(actual_portfolio_return) * 100) if actual_portfolio_return != 0 else 0
        mae = np.mean(list(prediction_errors.values())) if prediction_errors else 0
        mape = np.mean([abs(err / actual_returns[t]) * 100 
                       for t, err in prediction_errors.items() 
                       if actual_returns.get(t, 0) != 0]) if prediction_errors else 0
        
        # Calculate R²
        from sklearn.metrics import r2_score
        predicted_vals = [predicted_returns.get(t, 0) for t in tickers if t in actual_returns.index]
        actual_vals = [actual_returns[t] for t in tickers if t in actual_returns.index]
        r2 = float(r2_score(actual_vals, predicted_vals)) if len(predicted_vals) > 0 else 0
        
        response = {
            'success': True,
            'portfolio_metrics': {
                'predicted_return': float(predicted_portfolio_return),
                'actual_return': float(actual_portfolio_return),
                'error': float(portfolio_error),
                'error_pct': float(portfolio_error_pct),
                'mae': float(mae),
                'mape': float(mape),
                'r2': r2
            },
            'asset_details': asset_details,
            'train_period': {
                'start': train_prices.index[0].strftime('%Y-%m-%d'),
                'end': train_prices.index[-1].strftime('%Y-%m-%d'),
                'days': len(train_prices)
            },
            'test_period': {
                'start': test_prices.index[0].strftime('%Y-%m-%d'),
                'end': test_prices.index[-1].strftime('%Y-%m-%d'),
                'days': len(test_prices)
            },
            'model': ml_model,
            'strategy': opt_strategy
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


@app.route('/api/experiment/compare', methods=['POST'])
def compare_models():
    """Compare multiple models"""
    try:
        data = request.get_json()
        
        tickers = data.get('tickers', [])
        train_start = data.get('train_start_date')
        train_end = data.get('train_end_date')
        test_start = data.get('test_start_date')
        test_end = data.get('test_end_date')
        
        if not tickers:
            return jsonify({'error': 'No tickers provided'}), 400
        
        models_to_test = ['random_forest', 'xgboost', 'lightgbm', 'ensemble']
        results = {}
        
        for model_name in models_to_test:
            # Run experiment for each model
            experiment_data = {
                'tickers': tickers,
                'train_start_date': train_start,
                'train_end_date': train_end,
                'test_start_date': test_start,
                'test_end_date': test_end,
                'ml_model': model_name,
                'opt_strategy': 'mean_variance'
            }
            
            # Reuse the experiment logic (simplified for comparison)
            full_start = min(train_start, test_start)
            full_end = max(train_end, test_end)
            
            optimizer = PortfolioOptimizer(tickers=tickers, start_date=full_start, end_date=full_end)
            optimizer.collect_data()
            
            train_prices = optimizer.prices[(optimizer.prices.index >= train_start) & (optimizer.prices.index <= train_end)]
            test_prices = optimizer.prices[(optimizer.prices.index >= test_start) & (optimizer.prices.index <= test_end)]
            
            train_optimizer = PortfolioOptimizer(tickers=tickers, start_date=train_start, end_date=train_end)
            train_optimizer.collect_data()
            train_optimizer.engineer_features()
            
            use_rf = model_name in ['random_forest', 'ensemble', 'xgboost', 'lightgbm']
            
            train_optimizer.train_models(use_lstm=False, use_rf=use_rf, use_ensemble=(model_name == 'ensemble'))
            
            test_returns = test_prices.pct_change().dropna()
            actual_returns = test_returns.mean() * 252
            
            optimizer.engineer_features()
            predicted_returns = {}
            
            for ticker in tickers:
                model = None
                if f'{ticker}_ensemble' in train_optimizer.models and model_name == 'ensemble':
                    model = train_optimizer.models[f'{ticker}_ensemble']
                elif f'{ticker}_rf' in train_optimizer.models and model_name in ['random_forest', 'xgboost', 'lightgbm']:
                    model = train_optimizer.models[f'{ticker}_rf']  # Use RF for xgb/lgb until implemented
                
                ticker_features = optimizer.features[[col for col in optimizer.features.columns if col.startswith(ticker)]]
                test_features = ticker_features[(ticker_features.index >= test_start) & (ticker_features.index <= test_end)]
                
                if model and len(test_features) > 0:
                    predictions = model.predict(test_features)
                    predicted_returns[ticker] = np.mean(predictions) * 252
                else:
                    train_returns = train_prices[ticker].pct_change().dropna()
                    predicted_returns[ticker] = train_returns.mean() * 252
            
            equal_weights = pd.Series(1.0 / len(tickers), index=tickers)
            pred_portfolio = sum(predicted_returns.get(t, 0) * equal_weights.get(t, 0) for t in tickers)
            actual_portfolio = sum(actual_returns.get(t, 0) * equal_weights.get(t, 0) for t in tickers)
            
            errors = [abs(predicted_returns.get(t, 0) - actual_returns.get(t, 0)) for t in tickers if t in actual_returns.index]
            
            results[model_name] = {
                'predicted_return': float(pred_portfolio),
                'actual_return': float(actual_portfolio),
                'error': float(abs(pred_portfolio - actual_portfolio)),
                'error_pct': float((abs(pred_portfolio - actual_portfolio) / abs(actual_portfolio) * 100) if actual_portfolio != 0 else 0),
                'mae': float(np.mean(errors)) if errors else 0
            }
        
        return jsonify({'success': True, 'results': results})
        
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'active_sessions': len(optimizers)
    })


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Portfolio Optimization Flask Application")
    print("="*60)
    print("\n📊 Server starting...")
    print("🌐 Access the app at: http://localhost:5000")
    print("📡 API documentation: http://localhost:5000/api/health")
    print("\n💡 Press Ctrl+C to stop the server\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

