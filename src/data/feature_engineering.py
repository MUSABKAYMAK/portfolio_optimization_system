"""
Feature Engineering Module
Creates technical indicators and features for ML models
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Creates features from stock price data"""
    
    def __init__(self, data: pd.DataFrame, volume: Optional[pd.DataFrame] = None):
        """
        Initialize FeatureEngineer
        
        Args:
            data: DataFrame with price data (tickers as columns)
            volume: Optional DataFrame with volume data
        """
        self.data = data
        self.volume = volume
        self.features: Dict[str, pd.DataFrame] = {}
        
    def add_returns(self, periods: List[int] = [1, 5, 10, 20]) -> pd.DataFrame:
        """
        Add return features for multiple periods
        
        Args:
            periods: List of periods for return calculation
            
        Returns:
            DataFrame with return features
        """
        returns_df = pd.DataFrame(index=self.data.index)
        
        for period in periods:
            returns = self.data.pct_change(period)
            for col in returns.columns:
                returns_df[f'{col}_return_{period}d'] = returns[col]
        
        self.features['returns'] = returns_df
        logger.info(f"Added return features for periods: {periods}")
        return returns_df
    
    def add_sma(self, windows: List[int] = [20, 50, 200]) -> pd.DataFrame:
        """
        Add Simple Moving Average features
        
        Args:
            windows: List of window sizes
            
        Returns:
            DataFrame with SMA features
        """
        sma_df = pd.DataFrame(index=self.data.index)
        
        for window in windows:
            sma = self.data.rolling(window=window).mean()
            for col in sma.columns:
                sma_df[f'{col}_sma_{window}'] = sma[col]
                # Add price to SMA ratio
                sma_df[f'{col}_price_to_sma_{window}'] = self.data[col] / sma[col]
        
        self.features['sma'] = sma_df
        logger.info(f"Added SMA features for windows: {windows}")
        return sma_df
    
    def add_ema(self, spans: List[int] = [12, 26, 50]) -> pd.DataFrame:
        """
        Add Exponential Moving Average features
        
        Args:
            spans: List of span values
            
        Returns:
            DataFrame with EMA features
        """
        ema_df = pd.DataFrame(index=self.data.index)
        
        for span in spans:
            ema = self.data.ewm(span=span, adjust=False).mean()
            for col in ema.columns:
                ema_df[f'{col}_ema_{span}'] = ema[col]
                # Add price to EMA ratio
                ema_df[f'{col}_price_to_ema_{span}'] = self.data[col] / ema[col]
        
        self.features['ema'] = ema_df
        logger.info(f"Added EMA features for spans: {spans}")
        return ema_df
    
    def add_rsi(self, window: int = 14) -> pd.DataFrame:
        """
        Add Relative Strength Index
        
        Args:
            window: RSI window size
            
        Returns:
            DataFrame with RSI features
        """
        rsi_df = pd.DataFrame(index=self.data.index)
        
        for col in self.data.columns:
            delta = self.data[col].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
            
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            
            rsi_df[f'{col}_rsi_{window}'] = rsi
        
        self.features['rsi'] = rsi_df
        logger.info(f"Added RSI features with window: {window}")
        return rsi_df
    
    def add_macd(self, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """
        Add MACD (Moving Average Convergence Divergence) features
        
        Args:
            fast: Fast EMA period
            slow: Slow EMA period
            signal: Signal line period
            
        Returns:
            DataFrame with MACD features
        """
        macd_df = pd.DataFrame(index=self.data.index)
        
        for col in self.data.columns:
            ema_fast = self.data[col].ewm(span=fast, adjust=False).mean()
            ema_slow = self.data[col].ewm(span=slow, adjust=False).mean()
            
            macd = ema_fast - ema_slow
            signal_line = macd.ewm(span=signal, adjust=False).mean()
            histogram = macd - signal_line
            
            macd_df[f'{col}_macd'] = macd
            macd_df[f'{col}_macd_signal'] = signal_line
            macd_df[f'{col}_macd_histogram'] = histogram
        
        self.features['macd'] = macd_df
        logger.info("Added MACD features")
        return macd_df
    
    def add_bollinger_bands(self, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
        """
        Add Bollinger Bands features
        
        Args:
            window: Moving average window
            num_std: Number of standard deviations
            
        Returns:
            DataFrame with Bollinger Bands features
        """
        bb_df = pd.DataFrame(index=self.data.index)
        
        for col in self.data.columns:
            sma = self.data[col].rolling(window=window).mean()
            std = self.data[col].rolling(window=window).std()
            
            upper_band = sma + (std * num_std)
            lower_band = sma - (std * num_std)
            
            bb_df[f'{col}_bb_upper'] = upper_band
            bb_df[f'{col}_bb_middle'] = sma
            bb_df[f'{col}_bb_lower'] = lower_band
            bb_df[f'{col}_bb_width'] = (upper_band - lower_band) / sma
            bb_df[f'{col}_bb_position'] = (self.data[col] - lower_band) / (upper_band - lower_band)
        
        self.features['bollinger'] = bb_df
        logger.info("Added Bollinger Bands features")
        return bb_df
    
    def add_atr(self, window: int = 14, high: Optional[pd.DataFrame] = None,
                low: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Add Average True Range features
        
        Args:
            window: ATR window size
            high: High prices (if None, uses self.data)
            low: Low prices (if None, uses self.data)
            
        Returns:
            DataFrame with ATR features
        """
        if high is None:
            high = self.data
        if low is None:
            low = self.data
            
        atr_df = pd.DataFrame(index=self.data.index)
        
        for col in self.data.columns:
            if col in high.columns and col in low.columns:
                tr = pd.DataFrame({
                    'hl': high[col] - low[col],
                    'hc': abs(high[col] - self.data[col].shift(1)),
                    'lc': abs(low[col] - self.data[col].shift(1))
                }).max(axis=1)
                
                atr = tr.rolling(window=window).mean()
                atr_df[f'{col}_atr_{window}'] = atr
                atr_df[f'{col}_atr_ratio'] = atr / self.data[col]
        
        self.features['atr'] = atr_df
        logger.info("Added ATR features")
        return atr_df
    
    def add_volatility(self, windows: List[int] = [5, 10, 20, 60]) -> pd.DataFrame:
        """
        Add volatility features
        
        Args:
            windows: List of window sizes
            
        Returns:
            DataFrame with volatility features
        """
        vol_df = pd.DataFrame(index=self.data.index)
        returns = self.data.pct_change()
        
        for window in windows:
            vol = returns.rolling(window=window).std()
            for col in vol.columns:
                vol_df[f'{col}_volatility_{window}d'] = vol[col]
                # Annualized volatility
                vol_df[f'{col}_volatility_{window}d_annualized'] = vol[col] * np.sqrt(252)
        
        self.features['volatility'] = vol_df
        logger.info(f"Added volatility features for windows: {windows}")
        return vol_df
    
    def add_momentum(self, periods: List[int] = [5, 10, 20]) -> pd.DataFrame:
        """
        Add momentum features
        
        Args:
            periods: List of periods
            
        Returns:
            DataFrame with momentum features
        """
        mom_df = pd.DataFrame(index=self.data.index)
        
        for period in periods:
            momentum = self.data.diff(period)
            for col in momentum.columns:
                mom_df[f'{col}_momentum_{period}d'] = momentum[col]
                # Rate of change
                mom_df[f'{col}_roc_{period}d'] = (self.data[col] / self.data[col].shift(period) - 1) * 100
        
        self.features['momentum'] = mom_df
        logger.info(f"Added momentum features for periods: {periods}")
        return mom_df
    
    def add_volume_features(self) -> pd.DataFrame:
        """
        Add volume-based features
        
        Returns:
            DataFrame with volume features
        """
        if self.volume is None:
            logger.warning("No volume data available")
            return pd.DataFrame()
        
        vol_df = pd.DataFrame(index=self.data.index)
        
        for col in self.volume.columns:
            # Volume moving averages
            vol_df[f'{col}_volume_sma_20'] = self.volume[col].rolling(20).mean()
            vol_df[f'{col}_volume_ratio'] = self.volume[col] / self.volume[col].rolling(20).mean()
            
            # On-Balance Volume (OBV)
            returns = self.data[col].pct_change()
            obv = (np.sign(returns) * self.volume[col]).fillna(0).cumsum()
            vol_df[f'{col}_obv'] = obv
        
        self.features['volume'] = vol_df
        logger.info("Added volume features")
        return vol_df
    
    def add_all_features(self) -> pd.DataFrame:
        """
        Add all available features
        
        Returns:
            DataFrame with all features combined
        """
        logger.info("Generating all features...")
        
        self.add_returns()
        self.add_sma()
        self.add_ema()
        self.add_rsi()
        self.add_macd()
        self.add_bollinger_bands()
        self.add_volatility()
        self.add_momentum()
        
        if self.volume is not None:
            self.add_volume_features()
        
        # Combine all features
        all_features = pd.concat(self.features.values(), axis=1)
        
        # Drop rows with NaN values
        initial_rows = len(all_features)
        all_features = all_features.dropna()
        dropped_rows = initial_rows - len(all_features)
        
        logger.info(f"Generated {len(all_features.columns)} features")
        logger.info(f"Dropped {dropped_rows} rows due to NaN values")
        logger.info(f"Final dataset shape: {all_features.shape}")
        
        return all_features
    
    def get_features_for_ticker(self, ticker: str) -> pd.DataFrame:
        """
        Get all features for a specific ticker
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            DataFrame with features for the ticker
        """
        all_features = self.add_all_features()
        
        # Filter columns for this ticker
        ticker_features = all_features[[col for col in all_features.columns if col.startswith(ticker)]]
        
        logger.info(f"Extracted {len(ticker_features.columns)} features for {ticker}")
        return ticker_features

