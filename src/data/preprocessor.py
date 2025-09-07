"""
Data preprocessing utilities for financial time series and news data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import talib
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from transformers import AutoTokenizer
import logging

logger = logging.getLogger(__name__)


class TechnicalIndicators:
    """Calculate technical indicators for OHLCV data."""
    
    @staticmethod
    def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to OHLCV dataframe."""
        df = df.copy()
        
        # Price-based indicators
        df['rsi'] = talib.RSI(df['close'].values, timeperiod=14)
        df['macd'], df['macd_signal'], df['macd_hist'] = talib.MACD(df['close'].values)
        
        # Bollinger Bands
        df['bb_upper'], df['bb_middle'], df['bb_lower'] = talib.BBANDS(
            df['close'].values, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0
        )
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # Moving averages
        df['sma_20'] = talib.SMA(df['close'].values, timeperiod=20)
        df['ema_12'] = talib.EMA(df['close'].values, timeperiod=12)
        df['ema_26'] = talib.EMA(df['close'].values, timeperiod=26)
        
        # Volume indicators
        df['volume_sma'] = talib.SMA(df['volume'].values, timeperiod=20)
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        # Volatility
        df['atr'] = talib.ATR(df['high'].values, df['low'].values, df['close'].values, timeperiod=14)
        
        # Price changes
        df['price_change'] = df['close'].pct_change()
        df['price_change_5'] = df['close'].pct_change(5)
        df['high_low_ratio'] = (df['high'] - df['low']) / df['close']
        
        # Momentum indicators
        df['stoch_k'], df['stoch_d'] = talib.STOCH(
            df['high'].values, df['low'].values, df['close'].values
        )
        df['williams_r'] = talib.WILLR(
            df['high'].values, df['low'].values, df['close'].values, timeperiod=14
        )
        
        return df
    
    @staticmethod
    def add_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
        """Add candlestick pattern recognition."""
        df = df.copy()
        
        # Common candlestick patterns
        df['doji'] = talib.CDLDOJI(df['open'].values, df['high'].values, 
                                  df['low'].values, df['close'].values)
        df['hammer'] = talib.CDLHAMMER(df['open'].values, df['high'].values, 
                                      df['low'].values, df['close'].values)
        df['engulfing'] = talib.CDLENGULFING(df['open'].values, df['high'].values, 
                                           df['low'].values, df['close'].values)
        df['morning_star'] = talib.CDLMORNINGSTAR(df['open'].values, df['high'].values, 
                                                df['low'].values, df['close'].values)
        df['evening_star'] = talib.CDLEVENINGSTAR(df['open'].values, df['high'].values, 
                                                df['low'].values, df['close'].values)
        
        return df


class OrderBookFeatures:
    """Extract features from order book data."""
    
    @staticmethod
    def calculate_spread(bid_prices: np.array, ask_prices: np.array) -> np.array:
        """Calculate bid-ask spread."""
        return ask_prices[:, 0] - bid_prices[:, 0]  # Best bid-ask spread
    
    @staticmethod
    def calculate_imbalance(bid_volumes: np.array, ask_volumes: np.array) -> np.array:
        """Calculate order book imbalance."""
        total_bid = np.sum(bid_volumes, axis=1)
        total_ask = np.sum(ask_volumes, axis=1)
        return (total_bid - total_ask) / (total_bid + total_ask)
    
    @staticmethod
    def calculate_depth(bid_volumes: np.array, ask_volumes: np.array, 
                       levels: int = 5) -> Tuple[np.array, np.array]:
        """Calculate market depth at different levels."""
        bid_depth = np.cumsum(bid_volumes[:, :levels], axis=1)
        ask_depth = np.cumsum(ask_volumes[:, :levels], axis=1)
        return bid_depth, ask_depth
    
    @staticmethod
    def calculate_price_impact(bid_prices: np.array, ask_prices: np.array,
                             bid_volumes: np.array, ask_volumes: np.array,
                             trade_size: float = 1000) -> Tuple[np.array, np.array]:
        """Estimate price impact for given trade size."""
        # Simplified price impact calculation
        cumulative_bid_vol = np.cumsum(bid_volumes, axis=1)
        cumulative_ask_vol = np.cumsum(ask_volumes, axis=1)
        
        # Find level where cumulative volume exceeds trade size
        bid_impact = np.zeros(len(bid_prices))
        ask_impact = np.zeros(len(ask_prices))
        
        for i in range(len(bid_prices)):
            bid_idx = np.where(cumulative_bid_vol[i] >= trade_size)[0]
            ask_idx = np.where(cumulative_ask_vol[i] >= trade_size)[0]
            
            if len(bid_idx) > 0:
                bid_impact[i] = bid_prices[i, 0] - bid_prices[i, bid_idx[0]]
            if len(ask_idx) > 0:
                ask_impact[i] = ask_prices[i, ask_idx[0]] - ask_prices[i, 0]
        
        return bid_impact, ask_impact


class NewsPreprocessor:
    """Preprocess news and sentiment data."""
    
    def __init__(self, model_name: str = "ProsusAI/finbert"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = 512
    
    def preprocess_news(self, news_data: List[Dict]) -> pd.DataFrame:
        """Convert news data to structured format."""
        processed_news = []
        
        for article in news_data:
            processed_article = {
                'timestamp': pd.to_datetime(article.get('datetime', article.get('publishedAt'))),
                'headline': article.get('headline', article.get('title', '')),
                'summary': article.get('summary', article.get('description', '')),
                'source': article.get('source', ''),
                'url': article.get('url', ''),
                'sentiment': article.get('sentiment', 0.0),
                'relevance': article.get('relevance', 1.0)
            }
            processed_news.append(processed_article)
        
        df = pd.DataFrame(processed_news)
        if not df.empty:
            df = df.sort_values('timestamp')
            df.set_index('timestamp', inplace=True)
        
        return df
    
    def tokenize_text(self, texts: List[str]) -> Dict:
        """Tokenize text data for model input."""
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
    
    def aggregate_sentiment(self, news_df: pd.DataFrame, 
                          window: str = '1H') -> pd.DataFrame:
        """Aggregate sentiment scores over time windows."""
        if news_df.empty:
            return pd.DataFrame()
        
        # Resample news data to specified time window
        agg_sentiment = news_df.resample(window).agg({
            'sentiment': ['mean', 'std', 'count'],
            'relevance': 'mean'
        }).fillna(0)
        
        # Flatten column names
        agg_sentiment.columns = ['_'.join(col).strip() for col in agg_sentiment.columns]
        
        return agg_sentiment


class DataAligner:
    """Align different data sources to common time grid."""
    
    @staticmethod
    def align_to_common_timeframe(ohlcv_df: pd.DataFrame, 
                                 news_df: pd.DataFrame,
                                 orderbook_df: Optional[pd.DataFrame] = None,
                                 target_freq: str = '1min') -> Dict[str, pd.DataFrame]:
        """Align all data sources to common timeframe."""
        # Resample OHLCV data
        ohlcv_resampled = ohlcv_df.resample(target_freq).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
        
        # Add technical indicators
        ohlcv_resampled = TechnicalIndicators.add_indicators(ohlcv_resampled)
        
        # Resample news sentiment
        news_processor = NewsPreprocessor()
        news_resampled = news_processor.aggregate_sentiment(news_df, target_freq)
        
        # Align timestamps
        common_index = ohlcv_resampled.index.intersection(news_resampled.index)
        
        aligned_data = {
            'ohlcv': ohlcv_resampled.loc[common_index],
            'news': news_resampled.loc[common_index]
        }
        
        if orderbook_df is not None:
            # Resample order book data (simplified)
            orderbook_resampled = orderbook_df.resample(target_freq).last().dropna()
            orderbook_common = orderbook_resampled.index.intersection(common_index)
            aligned_data['orderbook'] = orderbook_resampled.loc[orderbook_common]
        
        return aligned_data
    
    @staticmethod
    def create_sequences(data: pd.DataFrame, sequence_length: int, 
                        target_column: str = 'close') -> Tuple[np.array, np.array]:
        """Create sequences for time series modeling."""
        sequences = []
        targets = []
        
        for i in range(sequence_length, len(data)):
            sequences.append(data.iloc[i-sequence_length:i].values)
            targets.append(data[target_column].iloc[i])
        
        return np.array(sequences), np.array(targets)


class FeatureScaler:
    """Scale features for model training."""
    
    def __init__(self, method: str = 'standard'):
        self.method = method
        self.scalers = {}
        
    def fit_transform(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Fit scalers and transform data."""
        scaled_data = {}
        
        for data_type, df in data.items():
            if self.method == 'standard':
                scaler = StandardScaler()
            elif self.method == 'minmax':
                scaler = MinMaxScaler()
            else:
                raise ValueError(f"Unknown scaling method: {self.method}")
            
            scaled_values = scaler.fit_transform(df.select_dtypes(include=[np.number]))
            scaled_df = pd.DataFrame(
                scaled_values, 
                index=df.index, 
                columns=df.select_dtypes(include=[np.number]).columns
            )
            
            # Add back non-numeric columns
            for col in df.select_dtypes(exclude=[np.number]).columns:
                scaled_df[col] = df[col]
            
            scaled_data[data_type] = scaled_df
            self.scalers[data_type] = scaler
        
        return scaled_data
    
    def transform(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Transform data using fitted scalers."""
        scaled_data = {}
        
        for data_type, df in data.items():
            if data_type in self.scalers:
                scaler = self.scalers[data_type]
                scaled_values = scaler.transform(df.select_dtypes(include=[np.number]))
                scaled_df = pd.DataFrame(
                    scaled_values, 
                    index=df.index, 
                    columns=df.select_dtypes(include=[np.number]).columns
                )
                
                # Add back non-numeric columns
                for col in df.select_dtypes(exclude=[np.number]).columns:
                    scaled_df[col] = df[col]
                
                scaled_data[data_type] = scaled_df
            else:
                scaled_data[data_type] = df
        
        return scaled_data
