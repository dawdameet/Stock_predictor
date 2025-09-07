#!/usr/bin/env python3
"""
Prediction script for making live predictions using the trained multi-modal system.
"""

import os
import sys
import logging
import argparse
import json
from datetime import datetime
from dotenv import load_dotenv

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.training_pipeline import MultiModalTrainingPipeline
from src.data.api_clients import DataAggregator
from src.data.preprocessor import DataAligner, NewsPreprocessor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


class StockPredictor:
    """Live stock prediction using trained models."""
    
    def __init__(self, models_dir: str, config_path: str, api_keys: dict):
        self.models_dir = models_dir
        self.config_path = config_path
        self.api_keys = api_keys
        
        # Initialize components
        self.data_aggregator = DataAggregator(api_keys)
        self.data_aligner = DataAligner()
        self.news_processor = NewsPreprocessor()
        
        # Load trained pipeline
        self.pipeline = MultiModalTrainingPipeline(config_path, api_keys)
        self.pipeline.load_models(models_dir)
    
    def get_live_data(self, symbol: str):
        """Fetch live data for prediction."""
        logger.info(f"Fetching live data for {symbol}")
        
        # Get recent OHLCV data
        ohlcv_data = self.data_aggregator.get_ohlcv_data(
            symbol=symbol,
            source='alpha_vantage',
            interval='1min',
            outputsize='compact'
        )
        
        # Get recent news
        news_data = self.data_aggregator.get_news_data(
            symbol=symbol,
            source='finnhub'
        )
        
        # Process news
        news_df = self.news_processor.preprocess_news(news_data)
        
        # Align data
        aligned_data = self.data_aligner.align_to_common_timeframe(
            ohlcv_df=ohlcv_data,
            news_df=news_df,
            target_freq='5min'
        )
        
        return aligned_data
    
    def make_prediction(self, symbol: str):
        """Make prediction for a symbol."""
        try:
            # Get live data
            live_data = self.get_live_data(symbol)
            
            if not live_data or 'ohlcv' not in live_data:
                return {'error': 'No data available for prediction'}
            
            ohlcv_data = live_data['ohlcv']
            news_data = live_data.get('news', None)
            
            # Prepare data for models
            sequence_length = 60  # From config
            
            if len(ohlcv_data) < sequence_length:
                return {'error': f'Insufficient data. Need at least {sequence_length} data points'}
            
            # Get last sequence for prediction
            recent_ohlcv = ohlcv_data.tail(sequence_length)
            
            # Prepare chart input
            chart_features = recent_ohlcv.select_dtypes(include=['number']).values
            chart_input = torch.FloatTensor(chart_features).unsqueeze(0)
            
            # Get specialist predictions
            specialist_predictions = {}
            
            # Chart prediction
            if self.pipeline.models_trained['chart']:
                chart_pred = self.pipeline.chart_predictor.predict(chart_input)
                specialist_predictions['chart'] = chart_pred['price'].flatten()
            
            # Sentiment prediction
            if self.pipeline.models_trained['sentiment'] and news_data is not None:
                sentiment_batch = self.pipeline.sentiment_predictor.prepare_news_data(
                    news_data.tail(20),  # Last 20 news items
                    time_window='1H'
                )
                
                if sentiment_batch['embeddings'].shape[0] > 0:
                    sentiment_pred, attention_weights = self.pipeline.sentiment_predictor.predict(sentiment_batch)
                    specialist_predictions['sentiment'] = sentiment_pred.flatten()
            
            # Fusion prediction
            final_prediction = None
            if self.pipeline.models_trained['fusion'] and len(specialist_predictions) >= 2:
                fusion_result = self.pipeline.fusion_layer.predict(specialist_predictions)
                final_prediction = fusion_result['prediction'][0]
            elif len(specialist_predictions) == 1:
                final_prediction = list(specialist_predictions.values())[0][0]
            
            # Calculate confidence and direction
            current_price = ohlcv_data['close'].iloc[-1]
            
            if final_prediction is not None:
                price_change = final_prediction - current_price
                price_change_pct = (price_change / current_price) * 100
                direction = 'UP' if price_change > 0 else 'DOWN' if price_change < 0 else 'SIDEWAYS'
                
                # Simple confidence calculation based on prediction magnitude
                confidence = min(abs(price_change_pct) * 10, 100)  # Scale to 0-100
            else:
                final_prediction = current_price
                price_change = 0
                price_change_pct = 0
                direction = 'SIDEWAYS'
                confidence = 0
            
            return {
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'current_price': float(current_price),
                'predicted_price': float(final_prediction),
                'price_change': float(price_change),
                'price_change_pct': float(price_change_pct),
                'direction': direction,
                'confidence': float(confidence),
                'specialist_predictions': {k: float(v[0]) for k, v in specialist_predictions.items()},
                'data_points_used': len(ohlcv_data)
            }
            
        except Exception as e:
            logger.error(f"Prediction failed for {symbol}: {e}")
            return {'error': str(e)}


def main():
    parser = argparse.ArgumentParser(description='Make stock predictions')
    parser.add_argument('--symbol', required=True, help='Stock symbol to predict')
    parser.add_argument('--config', default='config/model_config.yaml', 
                       help='Path to model configuration file')
    parser.add_argument('--models-dir', default='./models', 
                       help='Directory containing trained models')
    parser.add_argument('--output', help='Output file for prediction results (JSON)')
    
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
    
    try:
        # Initialize predictor
        predictor = StockPredictor(args.models_dir, args.config, api_keys)
        
        # Make prediction
        result = predictor.make_prediction(args.symbol.upper())
        
        # Output results
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(result, f, indent=2)
            logger.info(f"Prediction saved to {args.output}")
        
        # Print results
        if 'error' in result:
            logger.error(f"Prediction failed: {result['error']}")
            return 1
        else:
            print(f"\n🔮 Stock Prediction for {result['symbol']}")
            print(f"📅 Timestamp: {result['timestamp']}")
            print(f"💰 Current Price: ${result['current_price']:.2f}")
            print(f"🎯 Predicted Price: ${result['predicted_price']:.2f}")
            print(f"📈 Price Change: ${result['price_change']:.2f} ({result['price_change_pct']:.2f}%)")
            print(f"🧭 Direction: {result['direction']}")
            print(f"🎲 Confidence: {result['confidence']:.1f}%")
            print(f"📊 Data Points Used: {result['data_points_used']}")
            
            if result['specialist_predictions']:
                print(f"\n🤖 Specialist Predictions:")
                for model, pred in result['specialist_predictions'].items():
                    print(f"  {model.capitalize()}: ${pred:.2f}")
        
    except Exception as e:
        logger.error(f"Prediction script failed: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
