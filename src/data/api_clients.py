"""
API clients for fetching financial data from various free sources.
"""

import os
import time
import requests
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from alpha_vantage.timeseries import TimeSeries
import finnhub

logger = logging.getLogger(__name__)


class AlphaVantageClient:
    """Client for Alpha Vantage API - OHLCV data."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.ts = TimeSeries(key=api_key, output_format='pandas')
        self.rate_limit_delay = 12  # seconds between calls for free tier
        
    def get_intraday_data(self, symbol: str, interval: str = '1min', 
                         outputsize: str = 'compact') -> pd.DataFrame:
        """Fetch intraday OHLCV data."""
        try:
            data, meta_data = self.ts.get_intraday(
                symbol=symbol, 
                interval=interval, 
                outputsize=outputsize
            )
            data.index = pd.to_datetime(data.index)
            data.columns = ['open', 'high', 'low', 'close', 'volume']
            data = data.sort_index()
            time.sleep(self.rate_limit_delay)
            return data
        except Exception as e:
            logger.error(f"Error fetching intraday data for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_daily_data(self, symbol: str, outputsize: str = 'compact') -> pd.DataFrame:
        """Fetch daily OHLCV data."""
        try:
            data, meta_data = self.ts.get_daily(symbol=symbol, outputsize=outputsize)
            data.index = pd.to_datetime(data.index)
            data.columns = ['open', 'high', 'low', 'close', 'volume']
            data = data.sort_index()
            time.sleep(self.rate_limit_delay)
            return data
        except Exception as e:
            logger.error(f"Error fetching daily data for {symbol}: {e}")
            return pd.DataFrame()


class FinnhubClient:
    """Client for Finnhub API - OHLCV, news, and order book data."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = finnhub.Client(api_key=api_key)
        self.rate_limit_delay = 1  # seconds between calls
        
    def get_candles(self, symbol: str, resolution: str, 
                   from_timestamp: int, to_timestamp: int) -> pd.DataFrame:
        """Fetch candlestick data."""
        try:
            res = self.client.stock_candles(symbol, resolution, from_timestamp, to_timestamp)
            if res['s'] == 'ok':
                df = pd.DataFrame({
                    'timestamp': res['t'],
                    'open': res['o'],
                    'high': res['h'],
                    'low': res['l'],
                    'close': res['c'],
                    'volume': res['v']
                })
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
                df.set_index('timestamp', inplace=True)
                df = df.sort_index()
                time.sleep(self.rate_limit_delay)
                return df
            else:
                logger.warning(f"No data returned for {symbol}")
                return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error fetching candles for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_news(self, symbol: str, from_date: str, to_date: str) -> List[Dict]:
        """Fetch company news."""
        try:
            news = self.client.company_news(symbol, _from=from_date, to=to_date)
            time.sleep(self.rate_limit_delay)
            return news
        except Exception as e:
            logger.error(f"Error fetching news for {symbol}: {e}")
            return []
    
    def get_market_news(self, category: str = 'general') -> List[Dict]:
        """Fetch general market news."""
        try:
            news = self.client.general_news(category)
            time.sleep(self.rate_limit_delay)
            return news
        except Exception as e:
            logger.error(f"Error fetching market news: {e}")
            return []


class MarketauxClient:
    """Client for Marketaux API - News with sentiment."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.marketaux.com/v1"
        self.rate_limit_delay = 1
        
    def get_news(self, symbols: List[str] = None, limit: int = 50, 
                language: str = 'en') -> List[Dict]:
        """Fetch news with sentiment scores."""
        try:
            url = f"{self.base_url}/news/all"
            params = {
                'api_token': self.api_key,
                'limit': limit,
                'language': language
            }
            if symbols:
                params['symbols'] = ','.join(symbols)
                
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            time.sleep(self.rate_limit_delay)
            return data.get('data', [])
        except Exception as e:
            logger.error(f"Error fetching news from Marketaux: {e}")
            return []


class TwelveDataClient:
    """Client for Twelve Data API - OHLCV data."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.twelvedata.com"
        self.rate_limit_delay = 1
        
    def get_time_series(self, symbol: str, interval: str = '1min', 
                       outputsize: int = 5000) -> pd.DataFrame:
        """Fetch time series data."""
        try:
            url = f"{self.base_url}/time_series"
            params = {
                'symbol': symbol,
                'interval': interval,
                'outputsize': outputsize,
                'apikey': self.api_key
            }
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            if 'values' in data:
                df = pd.DataFrame(data['values'])
                df['datetime'] = pd.to_datetime(df['datetime'])
                df.set_index('datetime', inplace=True)
                df = df.astype(float)
                df.columns = ['open', 'high', 'low', 'close', 'volume']
                df = df.sort_index()
                time.sleep(self.rate_limit_delay)
                return df
            else:
                logger.warning(f"No data returned for {symbol}")
                return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error fetching time series for {symbol}: {e}")
            return pd.DataFrame()


class DataAggregator:
    """Aggregates data from multiple sources."""
    
    def __init__(self, api_keys: Dict[str, str]):
        self.clients = {}
        
        if 'alpha_vantage' in api_keys:
            self.clients['alpha_vantage'] = AlphaVantageClient(api_keys['alpha_vantage'])
        if 'finnhub' in api_keys:
            self.clients['finnhub'] = FinnhubClient(api_keys['finnhub'])
        if 'marketaux' in api_keys:
            self.clients['marketaux'] = MarketauxClient(api_keys['marketaux'])
        if 'twelve_data' in api_keys:
            self.clients['twelve_data'] = TwelveDataClient(api_keys['twelve_data'])
    
    def get_ohlcv_data(self, symbol: str, source: str = 'alpha_vantage', 
                      **kwargs) -> pd.DataFrame:
        """Get OHLCV data from specified source."""
        if source not in self.clients:
            raise ValueError(f"Source {source} not available")
            
        client = self.clients[source]
        
        if source == 'alpha_vantage':
            return client.get_intraday_data(symbol, **kwargs)
        elif source == 'finnhub':
            # Convert datetime to timestamps for Finnhub
            now = int(datetime.now().timestamp())
            week_ago = int((datetime.now() - timedelta(days=7)).timestamp())
            return client.get_candles(symbol, '1', week_ago, now, **kwargs)
        elif source == 'twelve_data':
            return client.get_time_series(symbol, **kwargs)
        
        return pd.DataFrame()
    
    def get_news_data(self, symbol: str, source: str = 'finnhub', 
                     **kwargs) -> List[Dict]:
        """Get news data from specified source."""
        if source not in self.clients:
            raise ValueError(f"Source {source} not available")
            
        client = self.clients[source]
        
        if source == 'finnhub':
            from_date = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
            to_date = datetime.now().strftime('%Y-%m-%d')
            return client.get_news(symbol, from_date, to_date)
        elif source == 'marketaux':
            return client.get_news([symbol], **kwargs)
        
        return []
