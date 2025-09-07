"""
Quant/HFT Probability Model - Order book and market microstructure analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from scipy import stats
from numba import jit

logger = logging.getLogger(__name__)


@jit(nopython=True)
def calculate_order_imbalance(bid_volumes, ask_volumes):
    """Fast calculation of order book imbalance."""
    total_bid = np.sum(bid_volumes)
    total_ask = np.sum(ask_volumes)
    if total_bid + total_ask == 0:
        return 0.0
    return (total_bid - total_ask) / (total_bid + total_ask)


@jit(nopython=True)
def calculate_weighted_mid_price(bid_prices, ask_prices, bid_volumes, ask_volumes):
    """Calculate volume-weighted mid price."""
    if len(bid_prices) == 0 or len(ask_prices) == 0:
        return 0.0
    
    total_bid_vol = np.sum(bid_volumes)
    total_ask_vol = np.sum(ask_volumes)
    
    if total_bid_vol + total_ask_vol == 0:
        return (bid_prices[0] + ask_prices[0]) / 2
    
    weighted_bid = bid_prices[0] * total_ask_vol
    weighted_ask = ask_prices[0] * total_bid_vol
    
    return (weighted_bid + weighted_ask) / (total_bid_vol + total_ask_vol)


class OrderBookFeatureExtractor:
    """Extract features from order book data."""
    
    def __init__(self, levels: int = 10):
        self.levels = levels
        
    def extract_features(self, order_book: Dict) -> np.ndarray:
        """Extract comprehensive order book features."""
        bid_prices = np.array(order_book.get('bid_prices', []))
        ask_prices = np.array(order_book.get('ask_prices', []))
        bid_volumes = np.array(order_book.get('bid_volumes', []))
        ask_volumes = np.array(order_book.get('ask_volumes', []))
        
        features = []
        
        if len(bid_prices) > 0 and len(ask_prices) > 0:
            # Basic spread features
            spread = ask_prices[0] - bid_prices[0]
            mid_price = (bid_prices[0] + ask_prices[0]) / 2
            relative_spread = spread / mid_price if mid_price > 0 else 0
            
            features.extend([spread, mid_price, relative_spread])
            
            # Order imbalance
            imbalance = calculate_order_imbalance(bid_volumes, ask_volumes)
            features.append(imbalance)
            
            # Weighted mid price
            weighted_mid = calculate_weighted_mid_price(
                bid_prices, ask_prices, bid_volumes, ask_volumes
            )
            features.append(weighted_mid)
            
            # Depth features
            total_bid_volume = np.sum(bid_volumes[:self.levels])
            total_ask_volume = np.sum(ask_volumes[:self.levels])
            features.extend([total_bid_volume, total_ask_volume])
            
            # Price impact estimation
            bid_impact = self._estimate_price_impact(bid_prices, bid_volumes, 1000)
            ask_impact = self._estimate_price_impact(ask_prices, ask_volumes, 1000)
            features.extend([bid_impact, ask_impact])
            
            # Slope features (price decay with depth)
            bid_slope = self._calculate_slope(bid_prices, bid_volumes)
            ask_slope = self._calculate_slope(ask_prices, ask_volumes)
            features.extend([bid_slope, ask_slope])
            
        else:
            # Fill with zeros if no data
            features = [0.0] * 12
        
        return np.array(features)
    
    def _estimate_price_impact(self, prices: np.ndarray, volumes: np.ndarray, 
                              trade_size: float) -> float:
        """Estimate price impact for given trade size."""
        if len(prices) == 0 or len(volumes) == 0:
            return 0.0
        
        cumulative_volume = np.cumsum(volumes)
        impact_level = np.searchsorted(cumulative_volume, trade_size)
        
        if impact_level >= len(prices):
            return abs(prices[-1] - prices[0])
        elif impact_level == 0:
            return 0.0
        else:
            return abs(prices[impact_level] - prices[0])
    
    def _calculate_slope(self, prices: np.ndarray, volumes: np.ndarray) -> float:
        """Calculate price-volume slope."""
        if len(prices) < 2:
            return 0.0
        
        cumulative_volume = np.cumsum(volumes)
        if len(cumulative_volume) < 2:
            return 0.0
        
        # Linear regression slope
        try:
            slope, _, _, _, _ = stats.linregress(cumulative_volume[:5], prices[:5])
            return slope
        except:
            return 0.0


class HawkesProcessModel(nn.Module):
    """Neural Hawkes Process for modeling trade arrival intensity."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Intensity function network
        self.intensity_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus()  # Ensure positive intensity
        )
        
        # Decay parameter
        self.decay_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus()
        )
        
    def forward(self, features, time_deltas):
        """
        Args:
            features: (batch_size, seq_len, input_dim)
            time_deltas: (batch_size, seq_len) - time since last event
        """
        base_intensity = self.intensity_net(features)
        decay_rate = self.decay_net(features)
        
        # Hawkes intensity with exponential decay
        intensity = base_intensity * torch.exp(-decay_rate * time_deltas.unsqueeze(-1))
        
        return intensity.squeeze(-1)


class SurvivalModel(nn.Module):
    """Survival model for predicting time to next trade/price change."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # Weibull distribution parameters
        self.scale_net = nn.Sequential(
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus()
        )
        
        self.shape_net = nn.Sequential(
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus()
        )
        
    def forward(self, x):
        features = self.feature_net(x)
        scale = self.scale_net(features)
        shape = self.shape_net(features)
        
        return scale, shape
    
    def survival_function(self, t, scale, shape):
        """Weibull survival function."""
        return torch.exp(-((t / scale) ** shape))
    
    def hazard_function(self, t, scale, shape):
        """Weibull hazard function."""
        return (shape / scale) * ((t / scale) ** (shape - 1))


class LOBClassificationModel(nn.Module):
    """Deep learning model for order book classification."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, 
                 num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        
        # CNN layers for local patterns
        self.conv1d = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(hidden_dim)
        )
        
        # LSTM for temporal patterns
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            dropout=dropout,
            batch_first=True
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        batch_size, seq_len, input_dim = x.shape
        
        # Apply CNN to each timestep
        conv_outputs = []
        for i in range(seq_len):
            conv_input = x[:, i, :].unsqueeze(1)  # (batch_size, 1, input_dim)
            conv_out = self.conv1d(conv_input)  # (batch_size, hidden_dim, 1)
            conv_outputs.append(conv_out.squeeze(-1))
        
        conv_features = torch.stack(conv_outputs, dim=1)  # (batch_size, seq_len, hidden_dim)
        
        # LSTM processing
        lstm_out, _ = self.lstm(conv_features)
        
        # Use last output for classification
        final_output = lstm_out[:, -1, :]
        logits = self.classifier(final_output)
        
        return logits


class QuantPredictor:
    """High-level interface for quantitative/HFT prediction."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.feature_extractor = OrderBookFeatureExtractor(
            levels=config.get('order_book_levels', 10)
        )
        self.model = None
        
    def build_model(self, input_dim: int):
        """Build the quantitative model based on configuration."""
        architecture = self.config.get('architecture', 'neural_hawkes')
        
        if architecture == 'neural_hawkes':
            self.model = HawkesProcessModel(
                input_dim=input_dim,
                hidden_dim=self.config.get('hidden_dim', 64)
            ).to(self.device)
        elif architecture == 'survival_model':
            self.model = SurvivalModel(
                input_dim=input_dim,
                hidden_dim=self.config.get('hidden_dim', 64)
            ).to(self.device)
        elif architecture == 'lob_classification':
            self.model = LOBClassificationModel(
                input_dim=input_dim,
                hidden_dim=self.config.get('hidden_dim', 128),
                num_classes=3,  # Up, Down, No change
                dropout=self.config.get('dropout', 0.2)
            ).to(self.device)
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        return self.model
    
    def prepare_order_book_data(self, order_book_data: List[Dict]) -> torch.Tensor:
        """Prepare order book data for model input."""
        features_list = []
        
        for ob in order_book_data:
            features = self.feature_extractor.extract_features(ob)
            features_list.append(features)
        
        if not features_list:
            return torch.zeros(1, 1, 12)  # Default feature size
        
        return torch.FloatTensor(np.array(features_list)).unsqueeze(0)
    
    def calculate_trade_intensity(self, features: torch.Tensor, 
                                time_deltas: torch.Tensor) -> torch.Tensor:
        """Calculate trade arrival intensity using Hawkes process."""
        if not isinstance(self.model, HawkesProcessModel):
            raise ValueError("Model must be HawkesProcessModel for intensity calculation")
        
        self.model.eval()
        with torch.no_grad():
            features = features.to(self.device)
            time_deltas = time_deltas.to(self.device)
            intensity = self.model(features, time_deltas)
        
        return intensity.cpu()
    
    def predict_survival_time(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Predict time to next significant event."""
        if not isinstance(self.model, SurvivalModel):
            raise ValueError("Model must be SurvivalModel for survival prediction")
        
        self.model.eval()
        with torch.no_grad():
            features = features.to(self.device)
            scale, shape = self.model(features)
            
            # Calculate expected survival time
            expected_time = scale * torch.exp(torch.lgamma(1 + 1/shape))
        
        return {
            'expected_time': expected_time.cpu(),
            'scale': scale.cpu(),
            'shape': shape.cpu()
        }
    
    def predict_price_direction(self, features: torch.Tensor) -> torch.Tensor:
        """Predict price direction using LOB classification."""
        if not isinstance(self.model, LOBClassificationModel):
            raise ValueError("Model must be LOBClassificationModel for direction prediction")
        
        self.model.eval()
        with torch.no_grad():
            features = features.to(self.device)
            logits = self.model(features)
            probabilities = F.softmax(logits, dim=-1)
        
        return probabilities.cpu()
    
    def train_step(self, features: torch.Tensor, targets: torch.Tensor,
                  optimizer: torch.optim.Optimizer, **kwargs) -> float:
        """Single training step."""
        self.model.train()
        optimizer.zero_grad()
        
        features = features.to(self.device)
        targets = targets.to(self.device)
        
        if isinstance(self.model, HawkesProcessModel):
            time_deltas = kwargs.get('time_deltas')
            if time_deltas is None:
                raise ValueError("time_deltas required for Hawkes model")
            
            time_deltas = time_deltas.to(self.device)
            predictions = self.model(features, time_deltas)
            loss = F.mse_loss(predictions, targets)
            
        elif isinstance(self.model, SurvivalModel):
            scale, shape = self.model(features)
            # Negative log-likelihood loss for Weibull distribution
            log_likelihood = (torch.log(shape) - torch.log(scale) + 
                            (shape - 1) * (torch.log(targets) - torch.log(scale)) -
                            ((targets / scale) ** shape))
            loss = -log_likelihood.mean()
            
        elif isinstance(self.model, LOBClassificationModel):
            logits = self.model(features)
            loss = F.cross_entropy(logits, targets.long())
            
        else:
            raise ValueError("Unknown model type")
        
        loss.backward()
        optimizer.step()
        
        return loss.item()
    
    def save_model(self, path: str):
        """Save model state."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'model_type': type(self.model).__name__
        }, path)
    
    def load_model(self, path: str, input_dim: int):
        """Load model state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.config = checkpoint['config']
        
        self.build_model(input_dim)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        return self.model


class QuantModelEvaluator:
    """Evaluate quantitative model performance."""
    
    @staticmethod
    def calculate_intensity_metrics(predicted_intensity: np.ndarray,
                                  actual_events: np.ndarray) -> Dict[str, float]:
        """Calculate metrics for intensity prediction."""
        # Mean absolute error
        mae = np.mean(np.abs(predicted_intensity - actual_events))
        
        # Correlation
        correlation = np.corrcoef(predicted_intensity, actual_events)[0, 1]
        if np.isnan(correlation):
            correlation = 0.0
        
        # Precision in predicting high-intensity periods
        high_intensity_threshold = np.percentile(predicted_intensity, 75)
        high_actual_threshold = np.percentile(actual_events, 75)
        
        predicted_high = predicted_intensity > high_intensity_threshold
        actual_high = actual_events > high_actual_threshold
        
        precision = np.sum(predicted_high & actual_high) / (np.sum(predicted_high) + 1e-8)
        recall = np.sum(predicted_high & actual_high) / (np.sum(actual_high) + 1e-8)
        
        return {
            'mae': mae,
            'correlation': correlation,
            'precision': precision,
            'recall': recall
        }
    
    @staticmethod
    def calculate_survival_metrics(predicted_times: np.ndarray,
                                 actual_times: np.ndarray) -> Dict[str, float]:
        """Calculate metrics for survival time prediction."""
        # Mean absolute percentage error
        mape = np.mean(np.abs((actual_times - predicted_times) / actual_times)) * 100
        
        # Concordance index (C-index)
        concordant_pairs = 0
        total_pairs = 0
        
        for i in range(len(predicted_times)):
            for j in range(i + 1, len(predicted_times)):
                if actual_times[i] != actual_times[j]:
                    total_pairs += 1
                    if ((actual_times[i] > actual_times[j] and 
                         predicted_times[i] > predicted_times[j]) or
                        (actual_times[i] < actual_times[j] and 
                         predicted_times[i] < predicted_times[j])):
                        concordant_pairs += 1
        
        c_index = concordant_pairs / (total_pairs + 1e-8)
        
        return {
            'mape': mape,
            'c_index': c_index
        }
    
    @staticmethod
    def calculate_classification_metrics(y_true: np.ndarray, 
                                       y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate classification metrics."""
        accuracy = np.mean(y_true == y_pred)
        
        # Per-class precision and recall
        classes = np.unique(y_true)
        precision_per_class = []
        recall_per_class = []
        
        for cls in classes:
            tp = np.sum((y_true == cls) & (y_pred == cls))
            fp = np.sum((y_true != cls) & (y_pred == cls))
            fn = np.sum((y_true == cls) & (y_pred != cls))
            
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            
            precision_per_class.append(precision)
            recall_per_class.append(recall)
        
        return {
            'accuracy': accuracy,
            'avg_precision': np.mean(precision_per_class),
            'avg_recall': np.mean(recall_per_class)
        }
