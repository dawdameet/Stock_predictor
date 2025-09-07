"""
Training pipeline for the multi-modal stock prediction system.
"""

import os
import yaml
import logging
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

from ..data.api_clients import DataAggregator
from ..data.preprocessor import DataAligner, FeatureScaler, NewsPreprocessor
from ..models.chart_model import ChartPredictor
from ..models.sentiment_model import SentimentPredictor
from ..models.quant_model import QuantPredictor
from ..fusion.fusion_layer import FusionLayer

logger = logging.getLogger(__name__)


class MultiModalTrainingPipeline:
    """Complete training pipeline for the multi-modal stock prediction system."""
    
    def __init__(self, config_path: str, api_keys: Dict[str, str]):
        """Initialize the training pipeline."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.api_keys = api_keys
        self.data_aggregator = DataAggregator(api_keys)
        
        # Initialize models
        self.chart_predictor = ChartPredictor(self.config['chart_model'])
        self.sentiment_predictor = SentimentPredictor(self.config['sentiment_model'])
        self.quant_predictor = QuantPredictor(self.config['quant_model'])
        self.fusion_layer = FusionLayer(self.config['fusion'])
        
        # Data processors
        self.data_aligner = DataAligner()
        self.feature_scaler = FeatureScaler(method='standard')
        self.news_processor = NewsPreprocessor()
        
        # Training state
        self.models_trained = {
            'chart': False,
            'sentiment': False,
            'quant': False,
            'fusion': False
        }
        
    def collect_training_data(self, symbols: List[str], days: int = 30) -> Dict[str, pd.DataFrame]:
        """Collect training data for all symbols."""
        logger.info(f"Collecting training data for {len(symbols)} symbols over {days} days")
        
        all_data = {}
        
        for symbol in symbols:
            logger.info(f"Collecting data for {symbol}")
            
            try:
                # Get OHLCV data
                ohlcv_data = self.data_aggregator.get_ohlcv_data(
                    symbol=symbol,
                    source='alpha_vantage',
                    interval='1min',
                    outputsize='full'
                )
                
                # Get news data
                news_data = self.data_aggregator.get_news_data(
                    symbol=symbol,
                    source='finnhub'
                )
                
                # Process news data
                news_df = self.news_processor.preprocess_news(news_data)
                
                # Align data to common timeframe
                aligned_data = self.data_aligner.align_to_common_timeframe(
                    ohlcv_df=ohlcv_data,
                    news_df=news_df,
                    target_freq='5min'  # 5-minute intervals for training
                )
                
                all_data[symbol] = aligned_data
                
            except Exception as e:
                logger.error(f"Error collecting data for {symbol}: {e}")
                continue
        
        return all_data
    
    def prepare_training_datasets(self, raw_data: Dict[str, Dict[str, pd.DataFrame]]) -> Dict[str, Dict]:
        """Prepare datasets for each specialist model."""
        logger.info("Preparing training datasets for specialist models")
        
        datasets = {
            'chart': {'X': [], 'y': []},
            'sentiment': {'X': [], 'y': []},
            'quant': {'X': [], 'y': []},
            'targets': []
        }
        
        sequence_length = self.config['chart_model']['sequence_length']
        
        for symbol, data_dict in raw_data.items():
            ohlcv_data = data_dict['ohlcv']
            news_data = data_dict['news']
            
            if len(ohlcv_data) < sequence_length + 1:
                logger.warning(f"Insufficient data for {symbol}, skipping")
                continue
            
            # Prepare chart data
            chart_X, chart_y = self.data_aligner.create_sequences(
                ohlcv_data, 
                sequence_length=sequence_length,
                target_column='close'
            )
            
            # Prepare sentiment data
            sentiment_batch = self.sentiment_predictor.prepare_news_data(
                news_data, 
                time_window='5min'
            )
            
            # Align sentiment data with chart targets
            if len(sentiment_batch['timestamps']) > 0:
                # Match timestamps
                chart_timestamps = ohlcv_data.index[sequence_length:]
                aligned_sentiment_X = []
                aligned_targets = []
                
                for i, timestamp in enumerate(chart_timestamps):
                    # Find closest sentiment data
                    closest_idx = self._find_closest_timestamp(
                        timestamp, sentiment_batch['timestamps']
                    )
                    
                    if closest_idx is not None:
                        aligned_sentiment_X.append({
                            'embeddings': sentiment_batch['embeddings'][closest_idx:closest_idx+1],
                            'metadata': sentiment_batch['metadata'][closest_idx:closest_idx+1],
                            'attention_masks': sentiment_batch['attention_masks'][closest_idx:closest_idx+1]
                        })
                        aligned_targets.append(chart_y[i])
                
                if aligned_sentiment_X:
                    # Stack sentiment data
                    stacked_sentiment = {
                        'embeddings': torch.cat([x['embeddings'] for x in aligned_sentiment_X], dim=0),
                        'metadata': torch.cat([x['metadata'] for x in aligned_sentiment_X], dim=0),
                        'attention_masks': torch.cat([x['attention_masks'] for x in aligned_sentiment_X], dim=0)
                    }
                    
                    datasets['sentiment']['X'].append(stacked_sentiment)
                    datasets['sentiment']['y'].extend(aligned_targets)
            
            # Add chart data
            datasets['chart']['X'].append(chart_X)
            datasets['chart']['y'].extend(chart_y)
            
            # Add targets for fusion training
            datasets['targets'].extend(chart_y)
        
        # Convert to appropriate formats
        if datasets['chart']['X']:
            datasets['chart']['X'] = np.concatenate(datasets['chart']['X'], axis=0)
            datasets['chart']['y'] = np.array(datasets['chart']['y'])
        
        return datasets
    
    def _find_closest_timestamp(self, target_timestamp, timestamp_list):
        """Find the closest timestamp in the list."""
        if not timestamp_list:
            return None
        
        min_diff = float('inf')
        closest_idx = None
        
        for i, ts in enumerate(timestamp_list):
            diff = abs((target_timestamp - ts).total_seconds())
            if diff < min_diff:
                min_diff = diff
                closest_idx = i
        
        # Only return if within 10 minutes
        return closest_idx if min_diff <= 600 else None
    
    def train_specialist_models(self, datasets: Dict[str, Dict]) -> Dict[str, Dict]:
        """Train all specialist models."""
        logger.info("Training specialist models")
        
        training_results = {}
        
        # Train Chart Model
        if datasets['chart']['X'].size > 0:
            logger.info("Training chart prediction model")
            chart_results = self._train_chart_model(
                datasets['chart']['X'], 
                datasets['chart']['y']
            )
            training_results['chart'] = chart_results
            self.models_trained['chart'] = True
        
        # Train Sentiment Model
        if datasets['sentiment']['X']:
            logger.info("Training sentiment model")
            sentiment_results = self._train_sentiment_model(
                datasets['sentiment']['X'], 
                datasets['sentiment']['y']
            )
            training_results['sentiment'] = sentiment_results
            self.models_trained['sentiment'] = True
        
        # Note: Quant model training would require order book data
        # For now, we'll skip it in this basic implementation
        
        return training_results
    
    def _train_chart_model(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train the chart prediction model."""
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=False
        )
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train)
        X_val_tensor = torch.FloatTensor(X_val)
        y_train_tensor = torch.FloatTensor(y_train)
        y_val_tensor = torch.FloatTensor(y_val)
        
        # Build model
        input_size = X_train.shape[-1]
        self.chart_predictor.build_model(input_size)
        
        # Training setup
        optimizer = torch.optim.Adam(
            self.chart_predictor.model.parameters(),
            lr=self.config['training']['learning_rate']
        )
        criterion = torch.nn.MSELoss()
        
        # Training loop
        num_epochs = self.config['training']['epochs']
        batch_size = self.config['training']['batch_size']
        
        train_losses = []
        val_losses = []
        
        for epoch in range(num_epochs):
            epoch_losses = []
            
            # Mini-batch training
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                loss = self.chart_predictor.train_step(batch_X, batch_y, optimizer, criterion)
                epoch_losses.append(loss)
            
            avg_train_loss = np.mean(epoch_losses)
            train_losses.append(avg_train_loss)
            
            # Validation
            val_predictions = self.chart_predictor.predict(X_val_tensor)
            val_loss = mean_squared_error(y_val, val_predictions['price'].flatten())
            val_losses.append(val_loss)
            
            if epoch % 10 == 0:
                logger.info(f"Chart Model - Epoch {epoch}: Train Loss = {avg_train_loss:.6f}, Val Loss = {val_loss:.6f}")
        
        return {
            'final_train_loss': train_losses[-1],
            'final_val_loss': val_losses[-1],
            'best_val_loss': min(val_losses)
        }
    
    def _train_sentiment_model(self, X_list: List[Dict], y: List[float]) -> Dict[str, float]:
        """Train the sentiment model."""
        if not X_list or not y:
            return {'error': 'No sentiment data available'}
        
        # Build model
        self.sentiment_predictor.build_aggregation_model()
        
        # Combine all sentiment data
        combined_X = {
            'embeddings': torch.cat([x['embeddings'] for x in X_list], dim=0),
            'metadata': torch.cat([x['metadata'] for x in X_list], dim=0),
            'attention_masks': torch.cat([x['attention_masks'] for x in X_list], dim=0)
        }
        
        y_array = np.array(y)
        
        # Split data
        split_idx = int(0.8 * len(y_array))
        
        train_X = {
            'embeddings': combined_X['embeddings'][:split_idx],
            'metadata': combined_X['metadata'][:split_idx],
            'attention_masks': combined_X['attention_masks'][:split_idx]
        }
        
        val_X = {
            'embeddings': combined_X['embeddings'][split_idx:],
            'metadata': combined_X['metadata'][split_idx:],
            'attention_masks': combined_X['attention_masks'][split_idx:]
        }
        
        y_train = y_array[:split_idx]
        y_val = y_array[split_idx:]
        
        # Training setup
        optimizer = torch.optim.Adam(
            self.sentiment_predictor.aggregation_model.parameters(),
            lr=self.config['training']['learning_rate']
        )
        criterion = torch.nn.MSELoss()
        
        # Training loop
        num_epochs = self.config['training']['epochs']
        train_losses = []
        val_losses = []
        
        for epoch in range(num_epochs):
            # Training step
            train_loss = self.sentiment_predictor.train_step(
                train_X, torch.FloatTensor(y_train), optimizer, criterion
            )
            train_losses.append(train_loss)
            
            # Validation
            val_predictions, _ = self.sentiment_predictor.predict(val_X)
            val_loss = mean_squared_error(y_val, val_predictions.flatten())
            val_losses.append(val_loss)
            
            if epoch % 10 == 0:
                logger.info(f"Sentiment Model - Epoch {epoch}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
        
        return {
            'final_train_loss': train_losses[-1],
            'final_val_loss': val_losses[-1],
            'best_val_loss': min(val_losses)
        }
    
    def train_fusion_model(self, datasets: Dict[str, Dict]) -> Dict[str, float]:
        """Train the fusion model using specialist predictions."""
        logger.info("Training fusion model")
        
        if not all([self.models_trained['chart'], self.models_trained['sentiment']]):
            raise ValueError("Specialist models must be trained before fusion model")
        
        # Generate specialist predictions on training data
        specialist_predictions = {}
        
        # Chart predictions
        if datasets['chart']['X'].size > 0:
            chart_X_tensor = torch.FloatTensor(datasets['chart']['X'])
            chart_preds = self.chart_predictor.predict(chart_X_tensor)
            specialist_predictions['chart'] = chart_preds['price'].flatten()
        
        # Sentiment predictions
        if datasets['sentiment']['X']:
            combined_sentiment_X = {
                'embeddings': torch.cat([x['embeddings'] for x in datasets['sentiment']['X']], dim=0),
                'metadata': torch.cat([x['metadata'] for x in datasets['sentiment']['X']], dim=0),
                'attention_masks': torch.cat([x['attention_masks'] for x in datasets['sentiment']['X']], dim=0)
            }
            
            sentiment_preds, _ = self.sentiment_predictor.predict(combined_sentiment_X)
            specialist_predictions['sentiment'] = sentiment_preds.flatten()
        
        # Align predictions (use minimum length)
        min_length = min(len(pred) for pred in specialist_predictions.values())
        for key in specialist_predictions:
            specialist_predictions[key] = specialist_predictions[key][:min_length]
        
        targets = np.array(datasets['targets'][:min_length])
        
        # Split for training and validation
        split_idx = int(0.8 * min_length)
        
        train_specialist_preds = {
            key: pred[:split_idx] for key, pred in specialist_predictions.items()
        }
        val_specialist_preds = {
            key: pred[split_idx:] for key, pred in specialist_predictions.items()
        }
        
        train_targets = targets[:split_idx]
        val_targets = targets[split_idx:]
        
        # Build and train fusion model
        specialist_dims = {key: 1 for key in specialist_predictions.keys()}
        self.fusion_layer.build_fusion_model(specialist_dims)
        
        fusion_results = self.fusion_layer.train(
            train_specialist_preds,
            train_targets,
            validation_data=(val_specialist_preds, val_targets)
        )
        
        self.models_trained['fusion'] = True
        
        return fusion_results
    
    def evaluate_models(self, test_data: Dict[str, Dict]) -> Dict[str, Dict]:
        """Evaluate all models on test data."""
        logger.info("Evaluating models")
        
        evaluation_results = {}
        
        # Prepare test datasets
        test_datasets = self.prepare_training_datasets(test_data)
        
        # Evaluate Chart Model
        if self.models_trained['chart'] and test_datasets['chart']['X'].size > 0:
            chart_X_tensor = torch.FloatTensor(test_datasets['chart']['X'])
            chart_predictions = self.chart_predictor.predict(chart_X_tensor)
            
            chart_metrics = self._calculate_chart_metrics(
                test_datasets['chart']['y'],
                chart_predictions['price'].flatten()
            )
            evaluation_results['chart'] = chart_metrics
        
        # Evaluate Sentiment Model
        if self.models_trained['sentiment'] and test_datasets['sentiment']['X']:
            combined_sentiment_X = {
                'embeddings': torch.cat([x['embeddings'] for x in test_datasets['sentiment']['X']], dim=0),
                'metadata': torch.cat([x['metadata'] for x in test_datasets['sentiment']['X']], dim=0),
                'attention_masks': torch.cat([x['attention_masks'] for x in test_datasets['sentiment']['X']], dim=0)
            }
            
            sentiment_predictions, _ = self.sentiment_predictor.predict(combined_sentiment_X)
            
            sentiment_metrics = self._calculate_sentiment_metrics(
                np.array(test_datasets['sentiment']['y']),
                sentiment_predictions.flatten()
            )
            evaluation_results['sentiment'] = sentiment_metrics
        
        # Evaluate Fusion Model
        if self.models_trained['fusion']:
            # Generate specialist predictions for fusion
            specialist_test_preds = {}
            
            if 'chart' in evaluation_results:
                specialist_test_preds['chart'] = chart_predictions['price'].flatten()
            
            if 'sentiment' in evaluation_results:
                specialist_test_preds['sentiment'] = sentiment_predictions.flatten()
            
            if specialist_test_preds:
                # Align predictions
                min_length = min(len(pred) for pred in specialist_test_preds.values())
                for key in specialist_test_preds:
                    specialist_test_preds[key] = specialist_test_preds[key][:min_length]
                
                test_targets = np.array(test_datasets['targets'][:min_length])
                
                fusion_predictions = self.fusion_layer.predict(specialist_test_preds)
                
                fusion_metrics = self._calculate_fusion_metrics(
                    test_targets,
                    fusion_predictions['prediction'].flatten(),
                    specialist_test_preds
                )
                evaluation_results['fusion'] = fusion_metrics
        
        return evaluation_results
    
    def _calculate_chart_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate chart model metrics."""
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        
        # Directional accuracy
        true_direction = np.sign(np.diff(y_true))
        pred_direction = np.sign(np.diff(y_pred))
        directional_accuracy = np.mean(true_direction == pred_direction)
        
        return {
            'mse': mse,
            'mae': mae,
            'directional_accuracy': directional_accuracy
        }
    
    def _calculate_sentiment_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate sentiment model metrics."""
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        
        correlation = np.corrcoef(y_true, y_pred)[0, 1]
        if np.isnan(correlation):
            correlation = 0.0
        
        return {
            'mse': mse,
            'mae': mae,
            'correlation': correlation
        }
    
    def _calculate_fusion_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                specialist_preds: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Calculate fusion model metrics."""
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        
        # Compare with individual specialists
        improvements = {}
        for name, specialist_pred in specialist_preds.items():
            specialist_mse = mean_squared_error(y_true, specialist_pred)
            improvement = (specialist_mse - mse) / specialist_mse * 100
            improvements[f'{name}_improvement'] = improvement
        
        return {
            'mse': mse,
            'mae': mae,
            **improvements
        }
    
    def save_models(self, save_dir: str):
        """Save all trained models."""
        os.makedirs(save_dir, exist_ok=True)
        
        if self.models_trained['chart']:
            self.chart_predictor.save_model(os.path.join(save_dir, 'chart_model.pt'))
        
        if self.models_trained['sentiment']:
            self.sentiment_predictor.save_model(os.path.join(save_dir, 'sentiment_model.pt'))
        
        if self.models_trained['quant']:
            self.quant_predictor.save_model(os.path.join(save_dir, 'quant_model.pt'))
        
        if self.models_trained['fusion']:
            self.fusion_layer.save_model(os.path.join(save_dir, 'fusion_model.pt'))
        
        # Save scaler
        joblib.dump(self.feature_scaler, os.path.join(save_dir, 'feature_scaler.pkl'))
        
        logger.info(f"Models saved to {save_dir}")
    
    def load_models(self, save_dir: str):
        """Load all trained models."""
        # Implementation for loading models
        # This would be used for inference or continued training
        pass
    
    def run_full_training_pipeline(self, symbols: List[str], days: int = 30) -> Dict[str, Dict]:
        """Run the complete training pipeline."""
        logger.info("Starting full training pipeline")
        
        # Collect data
        raw_data = self.collect_training_data(symbols, days)
        
        if not raw_data:
            raise ValueError("No data collected for training")
        
        # Split data for training and testing
        train_symbols = symbols[:int(0.8 * len(symbols))]
        test_symbols = symbols[int(0.8 * len(symbols)):]
        
        train_data = {k: v for k, v in raw_data.items() if k in train_symbols}
        test_data = {k: v for k, v in raw_data.items() if k in test_symbols}
        
        # Prepare datasets
        train_datasets = self.prepare_training_datasets(train_data)
        
        # Train specialist models
        specialist_results = self.train_specialist_models(train_datasets)
        
        # Train fusion model
        fusion_results = self.train_fusion_model(train_datasets)
        
        # Evaluate models
        evaluation_results = self.evaluate_models(test_data)
        
        # Save models
        self.save_models('./models')
        
        return {
            'training_results': {
                'specialists': specialist_results,
                'fusion': fusion_results
            },
            'evaluation_results': evaluation_results
        }
