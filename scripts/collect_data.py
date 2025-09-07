#!/usr/bin/env python3
"""
Data collection script for gathering historical stock data and news.
"""

import os
import sys
import logging
import argparse
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.data.api_clients import DataAggregator
from src.data.preprocessor import NewsPreprocessor, DataAligner

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def collect_and_save_data(symbols, days, output_dir, api_keys):
    """Collect and save historical data for given symbols."""
    
    # Initialize components
    data_aggregator = DataAggregator(api_keys)
    news_processor = NewsPreprocessor()
    data_aligner = DataAligner()
    
    os.makedirs(output_dir, exist_ok=True)
    
    for symbol in symbols:
        logger.info(f"Collecting data for {symbol}")
        
        try:
            # Collect OHLCV data
            logger.info(f"Fetching OHLCV data for {symbol}")
            ohlcv_data = data_aggregator.get_ohlcv_data(
                symbol=symbol,
                source='alpha_vantage',
                interval='1min',
                outputsize='full'
            )
            
            if ohlcv_data.empty:
                logger.warning(f"No OHLCV data found for {symbol}")
                continue
            
            # Collect news data
            logger.info(f"Fetching news data for {symbol}")
            news_data = data_aggregator.get_news_data(
                symbol=symbol,
                source='finnhub'
            )
            
            # Process news
            news_df = news_processor.preprocess_news(news_data)
            
            # Align data
            logger.info(f"Aligning data for {symbol}")
            aligned_data = data_aligner.align_to_common_timeframe(
                ohlcv_df=ohlcv_data,
                news_df=news_df,
                target_freq='5min'
            )
            
            # Save data
            symbol_dir = os.path.join(output_dir, symbol)
            os.makedirs(symbol_dir, exist_ok=True)
            
            # Save OHLCV data
            ohlcv_file = os.path.join(symbol_dir, 'ohlcv_data.csv')
            aligned_data['ohlcv'].to_csv(ohlcv_file)
            logger.info(f"Saved OHLCV data to {ohlcv_file}")
            
            # Save news data
            if 'news' in aligned_data and not aligned_data['news'].empty:
                news_file = os.path.join(symbol_dir, 'news_data.csv')
                aligned_data['news'].to_csv(news_file)
                logger.info(f"Saved news data to {news_file}")
            
            # Save metadata
            metadata = {
                'symbol': symbol,
                'collection_date': datetime.now().isoformat(),
                'days_requested': days,
                'ohlcv_records': len(aligned_data['ohlcv']),
                'news_records': len(aligned_data.get('news', [])),
                'date_range': {
                    'start': aligned_data['ohlcv'].index.min().isoformat(),
                    'end': aligned_data['ohlcv'].index.max().isoformat()
                }
            }
            
            import json
            metadata_file = os.path.join(symbol_dir, 'metadata.json')
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Data collection completed for {symbol}")
            logger.info(f"  OHLCV records: {metadata['ohlcv_records']}")
            logger.info(f"  News records: {metadata['news_records']}")
            
        except Exception as e:
            logger.error(f"Failed to collect data for {symbol}: {e}")
            continue


def main():
    parser = argparse.ArgumentParser(description='Collect historical stock data')
    parser.add_argument('--symbols', nargs='+', default=['AAPL', 'GOOGL', 'MSFT'], 
                       help='Stock symbols to collect data for')
    parser.add_argument('--days', type=int, default=30, 
                       help='Number of days of historical data')
    parser.add_argument('--output-dir', default='./data', 
                       help='Output directory for collected data')
    
    args = parser.parse_args()
    
    # Load environment variables
    load_dotenv()
    
    # Get API keys
    api_keys = {
        'alpha_vantage': os.getenv('ALPHA_VANTAGE_API_KEY'),
        'finnhub': os.getenv('FINNHUB_API_KEY'),
        'marketaux': os.getenv('MARKETAUX_API_KEY'),
        'twelve_data': os.getenv('TWELVE_DATA_API_KEY')
    }
    
    api_keys = {k: v for k, v in api_keys.items() if v is not None}
    
    if not api_keys:
        logger.error("No API keys found in environment variables")
        return 1
    
    logger.info(f"Starting data collection for symbols: {args.symbols}")
    logger.info(f"Historical period: {args.days} days")
    logger.info(f"Output directory: {args.output_dir}")
    
    collect_and_save_data(args.symbols, args.days, args.output_dir, api_keys)
    
    logger.info("Data collection completed!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
