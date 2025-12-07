"""
Data Collector Module
Handles fetching and preprocessing stock data from Yahoo Finance
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Optional, Dict
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCollector:
    """Collects and preprocesses stock market data"""
    
    def __init__(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
        interval: str = '1d'
    ):
        """
        Initialize DataCollector
        
        Args:
            tickers: List of stock ticker symbols
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            interval: Data interval (1d, 1wk, 1mo)
        """
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.interval = interval
        self.data: Optional[Dict[str, pd.DataFrame]] = None
        self.prices: Optional[pd.DataFrame] = None
        
    def fetch_data(self) -> Dict[str, pd.DataFrame]:
        """
        Fetch stock data from Yahoo Finance
        
        Returns:
            Dictionary mapping ticker to DataFrame with OHLCV data
        """
        logger.info(f"Fetching data for {len(self.tickers)} tickers...")
        
        data = {}
        failed_tickers = []
        
        for ticker in self.tickers:
            try:
                logger.info(f"Downloading {ticker}...")
                df = yf.download(
                    ticker,
                    start=self.start_date,
                    end=self.end_date,
                    interval=self.interval,
                    progress=False
                )
                print("df: ", df)
                print ("df shape: ", df.shape)
                
                if df.empty:
                    logger.warning(f"No data available for {ticker}")
                    failed_tickers.append(ticker)
                    continue
                    
                # Flatten multi-level columns if present
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                
                data[ticker] = df
                
            except Exception as e:
                logger.error(f"Error downloading {ticker}: {str(e)}")
                failed_tickers.append(ticker)
        
        if failed_tickers:
            logger.warning(f"Failed to download: {failed_tickers}")
            self.tickers = [t for t in self.tickers if t not in failed_tickers]
        
        self.data = data
        logger.info(f"Successfully downloaded data for {len(data)} tickers")
        return data
    
    def get_adjusted_close(self) -> pd.DataFrame:
        """
        Extract adjusted close prices for all tickers
        
        Returns:
            DataFrame with adjusted close prices
        """
        if self.data is None:
            self.fetch_data()
        
        prices = pd.DataFrame()
        
        for ticker, df in self.data.items():
            if 'Adj Close' in df.columns:
                prices[ticker] = df['Adj Close']
            elif 'Close' in df.columns:
                prices[ticker] = df['Close']
        
        # Forward fill then backward fill missing values
        prices = prices.fillna(method='ffill').fillna(method='bfill')
        
        self.prices = prices
        logger.info(f"Extracted prices: shape {prices.shape}")
        return prices
    
    def calculate_returns(
        self,
        method: str = 'simple',
        period: int = 1
    ) -> pd.DataFrame:
        """
        Calculate returns from price data
        
        Args:
            method: 'simple' or 'log' returns
            period: Number of periods for return calculation
            
        Returns:
            DataFrame with returns
        """
        if self.prices is None:
            self.get_adjusted_close()
        
        if method == 'simple':
            returns = self.prices.pct_change(period)
        elif method == 'log':
            returns = np.log(self.prices / self.prices.shift(period))
        else:
            raise ValueError("method must be 'simple' or 'log'")
        
        # Drop NaN values
        returns = returns.dropna()
        
        logger.info(f"Calculated {method} returns: shape {returns.shape}")
        return returns
    
    def get_volume_data(self) -> pd.DataFrame:
        """
        Extract volume data for all tickers
        
        Returns:
            DataFrame with volume data
        """
        if self.data is None:
            self.fetch_data()
        
        volumes = pd.DataFrame()
        
        for ticker, df in self.data.items():
            if 'Volume' in df.columns:
                volumes[ticker] = df['Volume']
        
        volumes = volumes.fillna(method='ffill').fillna(method='bfill')
        
        logger.info(f"Extracted volumes: shape {volumes.shape}")
        return volumes
    
    def get_full_data(self) -> pd.DataFrame:
        """
        Get full OHLCV data in a multi-level DataFrame
        
        Returns:
            DataFrame with multi-level columns (ticker, field)
        """
        if self.data is None:
            self.fetch_data()
        
        full_data = pd.DataFrame()
        
        for ticker, df in self.data.items():
            for col in df.columns:
                full_data[(ticker, col)] = df[col]
        
        full_data.columns = pd.MultiIndex.from_tuples(full_data.columns)
        
        return full_data
    
    def calculate_statistics(self) -> Dict[str, pd.Series]:
        """
        Calculate basic statistics for the stock data
        
        Returns:
            Dictionary with various statistics
        """
        returns = self.calculate_returns()
        
        stats = {
            'mean_return': returns.mean(),
            'std_return': returns.std(),
            'sharpe_ratio': returns.mean() / returns.std() * np.sqrt(252),
            'min_return': returns.min(),
            'max_return': returns.max(),
            'skewness': returns.skew(),
            'kurtosis': returns.kurtosis(),
        }
        
        logger.info("Calculated statistics for all tickers")
        return stats
    
    def validate_data(self) -> bool:
        """
        Validate the collected data
        
        Returns:
            True if data is valid, False otherwise
        """
        if self.data is None or len(self.data) == 0:
            logger.error("No data available")
            return False
        
        # Check for sufficient data points
        min_length = 252  # At least 1 year of daily data
        for ticker, df in self.data.items():
            if len(df) < min_length:
                logger.warning(f"{ticker} has only {len(df)} data points")
        
        # Check for excessive missing values
        if self.prices is not None:
            missing_pct = self.prices.isnull().sum() / len(self.prices) * 100
            if (missing_pct > 5).any():
                logger.warning(f"High missing values detected: \n{missing_pct}")
        
        logger.info("Data validation completed")
        return True

    def get_market_caps(self) -> pd.Series:
        """
        Fetch market capitalization for all tickers
        
        Returns:
            Series with market caps
        """
        logger.info("Fetching market capitalizations...")
        market_caps = {}
        
        for ticker in self.tickers:
            try:
                # Use fast_info for better performance
                info = yf.Ticker(ticker).fast_info
                market_caps[ticker] = info.market_cap
            except Exception as e:
                logger.warning(f"Could not fetch market cap for {ticker}: {e}")
                market_caps[ticker] = 1.0  # Fallback
                
        return pd.Series(market_caps)

