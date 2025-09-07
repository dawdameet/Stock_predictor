#!/usr/bin/env python3
"""
Training script for specialist models in the multi-modal stock prediction system.
"""

import os
import sys
import logging
import argparse
from dotenv import load_dotenv

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.training_pipeline import MultiModalTrainingPipeline

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train specialist models')
    parser.add_argument('--config', default='config/model_config.yaml', 
                       help='Path to model configuration file')
    parser.add_argument('--symbols', nargs='+', default=['AAPL', 'GOOGL', 'MSFT', 'TSLA'], 
                       help='Stock symbols to train on')
    parser.add_argument('--days', type=int, default=30, 
                       help='Number of days of historical data to collect')
    parser.add_argument('--models-dir', default='./models', 
                       help='Directory to save trained models')
    
    args = parser.parse_args()
    
    # Load environment variables
    load_dotenv()
    
    # Get API keys from environment
    api_keys = {
        'alpha_vantage': os.getenv('ALPHA_VANTAGE_API_KEY'),
        'finnhub': os.getenv('FINNHUB_API_KEY'),
        'marketaux': os.getenv('MARKETAUX_API_KEY'),
        'twelve_data': os.getenv('TWELVE_DATA_API_KEY')
    }
    
    # Filter out None values
    api_keys = {k: v for k, v in api_keys.items() if v is not None}
    
    if not api_keys:
        logger.error("No API keys found in environment variables")
        logger.error("Please set at least one of: ALPHA_VANTAGE_API_KEY, FINNHUB_API_KEY, MARKETAUX_API_KEY, TWELVE_DATA_API_KEY")
        return 1
    
    logger.info(f"Using API keys: {list(api_keys.keys())}")
    
    try:
        # Initialize training pipeline
        pipeline = MultiModalTrainingPipeline(args.config, api_keys)
        
        # Run training
        results = pipeline.run_full_training_pipeline(args.symbols, args.days)
        
        # Print results
        logger.info("Training completed successfully!")
        logger.info("Training Results:")
        for model_name, metrics in results['training_results']['specialists'].items():
            logger.info(f"  {model_name.capitalize()} Model:")
            for metric, value in metrics.items():
                logger.info(f"    {metric}: {value:.6f}")
        
        if 'fusion' in results['training_results']:
            logger.info("  Fusion Model:")
            for metric, value in results['training_results']['fusion'].items():
                logger.info(f"    {metric}: {value:.6f}")
        
        logger.info("\nEvaluation Results:")
        for model_name, metrics in results['evaluation_results'].items():
            logger.info(f"  {model_name.capitalize()} Model:")
            for metric, value in metrics.items():
                logger.info(f"    {metric}: {value:.6f}")
        
        logger.info(f"\nModels saved to: {args.models_dir}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
