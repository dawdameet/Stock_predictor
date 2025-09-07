"""
Chart Prediction Model - LSTM/Transformer for OHLCV time series analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
import math
import logging

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer model."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class LSTMChartModel(nn.Module):
    """LSTM-based chart prediction model."""
    
    def __init__(self, input_size: int, hidden_size: int = 128, 
                 num_layers: int = 2, dropout: float = 0.2, 
                 output_size: int = 1):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last output
        last_output = lstm_out[:, -1, :]
        last_output = self.dropout(last_output)
        
        output = self.fc(last_output)
        return output


class TransformerChartModel(nn.Module):
    """Transformer-based chart prediction model."""
    
    def __init__(self, input_size: int, d_model: int = 128, 
                 nhead: int = 8, num_layers: int = 4, 
                 dropout: float = 0.2, output_size: int = 1):
        super().__init__()
        
        self.d_model = d_model
        self.input_projection = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, output_size)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        x = self.input_projection(x) * math.sqrt(self.d_model)
        x = x.transpose(0, 1)  # (seq_len, batch_size, d_model)
        x = self.pos_encoder(x)
        x = x.transpose(0, 1)  # (batch_size, seq_len, d_model)
        
        # Create attention mask (optional)
        transformer_out = self.transformer(x)
        
        # Global average pooling or use last token
        pooled = transformer_out.mean(dim=1)  # (batch_size, d_model)
        pooled = self.dropout(pooled)
        
        output = self.fc(pooled)
        return output


class MultiTaskChartModel(nn.Module):
    """Multi-task model for price prediction and volatility estimation."""
    
    def __init__(self, input_size: int, hidden_size: int = 128,
                 architecture: str = 'transformer', **kwargs):
        super().__init__()
        
        if architecture == 'lstm':
            self.backbone = LSTMChartModel(
                input_size=input_size,
                hidden_size=hidden_size,
                output_size=hidden_size,
                **kwargs
            )
        elif architecture == 'transformer':
            self.backbone = TransformerChartModel(
                input_size=input_size,
                d_model=hidden_size,
                output_size=hidden_size,
                **kwargs
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        # Task-specific heads
        self.price_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 1)
        )
        
        self.volatility_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 1),
            nn.Softplus()  # Ensure positive volatility
        )
        
        self.direction_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 3),  # Up, Down, Sideways
            nn.Softmax(dim=-1)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        
        price_pred = self.price_head(features)
        volatility_pred = self.volatility_head(features)
        direction_pred = self.direction_head(features)
        
        return {
            'price': price_pred,
            'volatility': volatility_pred,
            'direction': direction_pred
        }


class ChartPredictor:
    """High-level interface for chart prediction."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler = None
        
    def build_model(self, input_size: int):
        """Build the model based on configuration."""
        self.model = MultiTaskChartModel(
            input_size=input_size,
            hidden_size=self.config.get('hidden_size', 128),
            architecture=self.config.get('architecture', 'transformer'),
            num_layers=self.config.get('num_layers', 4),
            dropout=self.config.get('dropout', 0.2)
        ).to(self.device)
        
        return self.model
    
    def prepare_data(self, data: pd.DataFrame, 
                    sequence_length: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare data for training/inference."""
        # Select features
        feature_columns = [col for col in data.columns 
                          if col not in ['close']]  # Exclude target
        
        X_data = data[feature_columns].values
        y_data = data['close'].values
        
        # Create sequences
        X_sequences = []
        y_sequences = []
        
        for i in range(sequence_length, len(data)):
            X_sequences.append(X_data[i-sequence_length:i])
            y_sequences.append(y_data[i])
        
        X_tensor = torch.FloatTensor(np.array(X_sequences))
        y_tensor = torch.FloatTensor(np.array(y_sequences))
        
        return X_tensor, y_tensor
    
    def train_step(self, X_batch: torch.Tensor, y_batch: torch.Tensor,
                  optimizer: torch.optim.Optimizer, criterion: nn.Module) -> float:
        """Single training step."""
        self.model.train()
        optimizer.zero_grad()
        
        X_batch = X_batch.to(self.device)
        y_batch = y_batch.to(self.device)
        
        predictions = self.model(X_batch)
        
        # Multi-task loss
        price_loss = criterion(predictions['price'].squeeze(), y_batch)
        
        # Calculate direction labels
        price_changes = torch.diff(y_batch)
        direction_labels = torch.zeros_like(price_changes, dtype=torch.long)
        direction_labels[price_changes > 0.001] = 0  # Up
        direction_labels[price_changes < -0.001] = 1  # Down
        direction_labels[(price_changes >= -0.001) & (price_changes <= 0.001)] = 2  # Sideways
        
        if len(direction_labels) > 0:
            direction_loss = F.cross_entropy(
                predictions['direction'][1:], 
                direction_labels.to(self.device)
            )
        else:
            direction_loss = torch.tensor(0.0, device=self.device)
        
        # Volatility loss (simplified)
        volatility_target = torch.abs(price_changes)
        if len(volatility_target) > 0:
            volatility_loss = F.mse_loss(
                predictions['volatility'][1:].squeeze(), 
                volatility_target.to(self.device)
            )
        else:
            volatility_loss = torch.tensor(0.0, device=self.device)
        
        total_loss = price_loss + 0.3 * direction_loss + 0.2 * volatility_loss
        
        total_loss.backward()
        optimizer.step()
        
        return total_loss.item()
    
    def predict(self, X: torch.Tensor) -> Dict[str, np.ndarray]:
        """Make predictions."""
        self.model.eval()
        
        with torch.no_grad():
            X = X.to(self.device)
            predictions = self.model(X)
            
            return {
                'price': predictions['price'].cpu().numpy(),
                'volatility': predictions['volatility'].cpu().numpy(),
                'direction': predictions['direction'].cpu().numpy()
            }
    
    def save_model(self, path: str):
        """Save model state."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config
        }, path)
        
    def load_model(self, path: str, input_size: int):
        """Load model state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.config = checkpoint['config']
        
        self.build_model(input_size)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        return self.model


class ChartModelEvaluator:
    """Evaluate chart prediction model performance."""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                         prices: np.ndarray) -> Dict[str, float]:
        """Calculate various performance metrics."""
        # Price prediction metrics
        mse = np.mean((y_true - y_pred) ** 2)
        mae = np.mean(np.abs(y_true - y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        # Directional accuracy
        true_direction = np.sign(np.diff(y_true))
        pred_direction = np.sign(np.diff(y_pred))
        directional_accuracy = np.mean(true_direction == pred_direction)
        
        # Trading metrics (simplified)
        returns = np.diff(prices) / prices[:-1]
        predicted_returns = np.diff(y_pred) / y_pred[:-1]
        
        # Correlation between predicted and actual returns
        return_correlation = np.corrcoef(returns, predicted_returns)[0, 1]
        
        return {
            'mse': mse,
            'mae': mae,
            'mape': mape,
            'directional_accuracy': directional_accuracy,
            'return_correlation': return_correlation if not np.isnan(return_correlation) else 0.0
        }
