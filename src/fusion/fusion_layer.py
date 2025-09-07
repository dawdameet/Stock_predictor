"""
Fusion Layer - Combines predictions from specialist models (Chart, Sentiment, Quant).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)


class LateFusionMLP(nn.Module):
    """Simple MLP for late fusion of specialist predictions."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = [64, 32], 
                 dropout: float = 0.2, output_dim: int = 1):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)


class AttentionFusion(nn.Module):
    """Attention-based fusion that dynamically weights specialist predictions."""
    
    def __init__(self, specialist_dims: Dict[str, int], hidden_dim: int = 128,
                 output_dim: int = 1, num_heads: int = 4):
        super().__init__()
        
        self.specialist_names = list(specialist_dims.keys())
        self.specialist_dims = specialist_dims
        
        # Project each specialist output to common dimension
        self.specialist_projections = nn.ModuleDict({
            name: nn.Linear(dim, hidden_dim) 
            for name, dim in specialist_dims.items()
        })
        
        # Multi-head attention for fusion
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        
        # Context network for generating attention weights
        self.context_net = nn.Sequential(
            nn.Linear(sum(specialist_dims.values()), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Final prediction layer
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
    def forward(self, specialist_outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Args:
            specialist_outputs: Dict with keys as specialist names and values as predictions
        """
        batch_size = list(specialist_outputs.values())[0].shape[0]
        
        # Project specialist outputs to common dimension
        projected_outputs = []
        all_outputs = []
        
        for name in self.specialist_names:
            if name in specialist_outputs:
                output = specialist_outputs[name]
                projected = self.specialist_projections[name](output)
                projected_outputs.append(projected)
                all_outputs.append(output)
            else:
                # Handle missing specialist (fill with zeros)
                projected = torch.zeros(batch_size, self.specialist_projections[name].out_features)
                projected_outputs.append(projected)
                all_outputs.append(torch.zeros(batch_size, self.specialist_dims[name]))
        
        # Stack for attention
        specialist_stack = torch.stack(projected_outputs, dim=1)  # (batch, num_specialists, hidden_dim)
        
        # Generate context for attention
        context_input = torch.cat(all_outputs, dim=-1)
        context = self.context_net(context_input).unsqueeze(1)  # (batch, 1, hidden_dim)
        
        # Apply attention
        attended_output, attention_weights = self.attention(
            query=context,
            key=specialist_stack,
            value=specialist_stack
        )
        
        # Final prediction
        final_output = attended_output.squeeze(1)  # (batch, hidden_dim)
        prediction = self.predictor(final_output)
        
        return {
            'prediction': prediction,
            'attention_weights': attention_weights,
            'specialist_contributions': projected_outputs
        }


class MixtureOfExperts(nn.Module):
    """Mixture of Experts fusion with gating network."""
    
    def __init__(self, specialist_dims: Dict[str, int], hidden_dim: int = 128,
                 output_dim: int = 1, num_experts: int = 3):
        super().__init__()
        
        self.specialist_names = list(specialist_dims.keys())
        self.num_experts = num_experts
        
        # Gating network
        total_input_dim = sum(specialist_dims.values())
        self.gating_network = nn.Sequential(
            nn.Linear(total_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts),
            nn.Softmax(dim=-1)
        )
        
        # Expert networks
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(total_input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, output_dim)
            )
            for _ in range(num_experts)
        ])
        
    def forward(self, specialist_outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Concatenate all specialist outputs
        outputs_list = []
        for name in self.specialist_names:
            if name in specialist_outputs:
                outputs_list.append(specialist_outputs[name])
            else:
                # Handle missing specialist
                batch_size = list(specialist_outputs.values())[0].shape[0]
                missing_dim = self.specialist_dims[name] if hasattr(self, 'specialist_dims') else 1
                outputs_list.append(torch.zeros(batch_size, missing_dim))
        
        combined_input = torch.cat(outputs_list, dim=-1)
        
        # Get gating weights
        gate_weights = self.gating_network(combined_input)  # (batch, num_experts)
        
        # Get expert predictions
        expert_predictions = []
        for expert in self.experts:
            expert_pred = expert(combined_input)
            expert_predictions.append(expert_pred)
        
        expert_stack = torch.stack(expert_predictions, dim=-1)  # (batch, output_dim, num_experts)
        
        # Weighted combination
        final_prediction = torch.sum(expert_stack * gate_weights.unsqueeze(1), dim=-1)
        
        return {
            'prediction': final_prediction,
            'gate_weights': gate_weights,
            'expert_predictions': expert_predictions
        }


class FusionLayer:
    """High-level interface for fusion of specialist models."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.fusion_method = config.get('method', 'late_fusion')
        self.meta_learner_type = config.get('meta_learner', 'xgboost')
        
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def build_fusion_model(self, specialist_dims: Dict[str, int]):
        """Build fusion model based on configuration."""
        if self.fusion_method == 'late_fusion':
            if self.meta_learner_type == 'mlp':
                total_dim = sum(specialist_dims.values())
                self.model = LateFusionMLP(
                    input_dim=total_dim,
                    hidden_dims=self.config.get('hidden_dims', [64, 32]),
                    dropout=self.config.get('dropout', 0.2)
                ).to(self.device)
            elif self.meta_learner_type == 'xgboost':
                self.model = xgb.XGBRegressor(
                    n_estimators=self.config.get('n_estimators', 100),
                    max_depth=self.config.get('max_depth', 6),
                    learning_rate=self.config.get('learning_rate', 0.1),
                    random_state=42
                )
            elif self.meta_learner_type == 'random_forest':
                self.model = RandomForestRegressor(
                    n_estimators=self.config.get('n_estimators', 100),
                    max_depth=self.config.get('max_depth', 10),
                    random_state=42
                )
            else:
                raise ValueError(f"Unknown meta learner: {self.meta_learner_type}")
                
        elif self.fusion_method == 'attention_fusion':
            self.model = AttentionFusion(
                specialist_dims=specialist_dims,
                hidden_dim=self.config.get('hidden_dim', 128),
                num_heads=self.config.get('num_heads', 4)
            ).to(self.device)
            
        elif self.fusion_method == 'mixture_of_experts':
            self.model = MixtureOfExperts(
                specialist_dims=specialist_dims,
                hidden_dim=self.config.get('hidden_dim', 128),
                num_experts=self.config.get('num_experts', 3)
            ).to(self.device)
            
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")
        
        return self.model
    
    def prepare_fusion_input(self, specialist_predictions: Dict[str, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
        """Prepare input for fusion model."""
        if self.fusion_method == 'late_fusion' and self.meta_learner_type in ['xgboost', 'random_forest']:
            # For sklearn models, concatenate and return numpy array
            predictions_list = []
            for name in sorted(specialist_predictions.keys()):
                pred = specialist_predictions[name]
                if pred.ndim == 1:
                    pred = pred.reshape(-1, 1)
                predictions_list.append(pred)
            
            combined = np.concatenate(predictions_list, axis=1)
            return self.scaler.transform(combined) if self.is_fitted else combined
            
        else:
            # For PyTorch models, return dict of tensors
            torch_predictions = {}
            for name, pred in specialist_predictions.items():
                if isinstance(pred, np.ndarray):
                    torch_predictions[name] = torch.FloatTensor(pred)
                else:
                    torch_predictions[name] = pred
            return torch_predictions
    
    def train(self, specialist_predictions: Dict[str, np.ndarray], 
             targets: np.ndarray, validation_data: Optional[Tuple] = None) -> Dict[str, float]:
        """Train the fusion model."""
        if self.fusion_method == 'late_fusion' and self.meta_learner_type in ['xgboost', 'random_forest']:
            return self._train_sklearn_model(specialist_predictions, targets, validation_data)
        else:
            return self._train_pytorch_model(specialist_predictions, targets, validation_data)
    
    def _train_sklearn_model(self, specialist_predictions: Dict[str, np.ndarray], 
                           targets: np.ndarray, validation_data: Optional[Tuple] = None) -> Dict[str, float]:
        """Train sklearn-based fusion model."""
        # Prepare training data
        X_train = self.prepare_fusion_input(specialist_predictions)
        
        # Fit scaler
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.is_fitted = True
        
        # Train model
        self.model.fit(X_train_scaled, targets)
        
        # Calculate training metrics
        train_pred = self.model.predict(X_train_scaled)
        train_mse = np.mean((targets - train_pred) ** 2)
        train_mae = np.mean(np.abs(targets - train_pred))
        
        metrics = {
            'train_mse': train_mse,
            'train_mae': train_mae
        }
        
        # Validation metrics
        if validation_data is not None:
            val_specialist_preds, val_targets = validation_data
            X_val = self.prepare_fusion_input(val_specialist_preds)
            val_pred = self.model.predict(X_val)
            
            val_mse = np.mean((val_targets - val_pred) ** 2)
            val_mae = np.mean(np.abs(val_targets - val_pred))
            
            metrics.update({
                'val_mse': val_mse,
                'val_mae': val_mae
            })
        
        return metrics
    
    def _train_pytorch_model(self, specialist_predictions: Dict[str, np.ndarray], 
                           targets: np.ndarray, validation_data: Optional[Tuple] = None) -> Dict[str, float]:
        """Train PyTorch-based fusion model."""
        # Convert to tensors
        torch_predictions = self.prepare_fusion_input(specialist_predictions)
        targets_tensor = torch.FloatTensor(targets).to(self.device)
        
        # Setup training
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.get('learning_rate', 0.001))
        criterion = nn.MSELoss()
        
        num_epochs = self.config.get('epochs', 100)
        best_val_loss = float('inf')
        patience = self.config.get('patience', 10)
        patience_counter = 0
        
        train_losses = []
        val_losses = []
        
        for epoch in range(num_epochs):
            # Training step
            self.model.train()
            optimizer.zero_grad()
            
            # Move tensors to device
            device_predictions = {}
            for name, tensor in torch_predictions.items():
                device_predictions[name] = tensor.to(self.device)
            
            outputs = self.model(device_predictions)
            
            if isinstance(outputs, dict):
                loss = criterion(outputs['prediction'].squeeze(), targets_tensor)
            else:
                loss = criterion(outputs.squeeze(), targets_tensor)
            
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            
            # Validation step
            if validation_data is not None:
                val_specialist_preds, val_targets = validation_data
                val_torch_preds = self.prepare_fusion_input(val_specialist_preds)
                val_targets_tensor = torch.FloatTensor(val_targets).to(self.device)
                
                self.model.eval()
                with torch.no_grad():
                    val_device_preds = {}
                    for name, tensor in val_torch_preds.items():
                        val_device_preds[name] = tensor.to(self.device)
                    
                    val_outputs = self.model(val_device_preds)
                    
                    if isinstance(val_outputs, dict):
                        val_loss = criterion(val_outputs['prediction'].squeeze(), val_targets_tensor)
                    else:
                        val_loss = criterion(val_outputs.squeeze(), val_targets_tensor)
                    
                    val_losses.append(val_loss.item())
                
                # Early stopping
                if val_loss.item() < best_val_loss:
                    best_val_loss = val_loss.item()
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f"Early stopping at epoch {epoch}")
                        break
        
        metrics = {
            'train_mse': train_losses[-1],
            'final_epoch': epoch
        }
        
        if val_losses:
            metrics['val_mse'] = val_losses[-1]
            metrics['best_val_mse'] = best_val_loss
        
        return metrics
    
    def predict(self, specialist_predictions: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Make predictions using the fusion model."""
        if self.fusion_method == 'late_fusion' and self.meta_learner_type in ['xgboost', 'random_forest']:
            X = self.prepare_fusion_input(specialist_predictions)
            prediction = self.model.predict(X)
            
            return {
                'prediction': prediction,
                'confidence': np.ones_like(prediction) * 0.5  # Placeholder confidence
            }
        else:
            self.model.eval()
            torch_predictions = self.prepare_fusion_input(specialist_predictions)
            
            with torch.no_grad():
                device_predictions = {}
                for name, tensor in torch_predictions.items():
                    device_predictions[name] = tensor.to(self.device)
                
                outputs = self.model(device_predictions)
                
                if isinstance(outputs, dict):
                    result = {
                        'prediction': outputs['prediction'].cpu().numpy()
                    }
                    
                    # Add additional outputs if available
                    if 'attention_weights' in outputs:
                        result['attention_weights'] = outputs['attention_weights'].cpu().numpy()
                    if 'gate_weights' in outputs:
                        result['gate_weights'] = outputs['gate_weights'].cpu().numpy()
                    if 'specialist_contributions' in outputs:
                        result['specialist_contributions'] = [
                            contrib.cpu().numpy() for contrib in outputs['specialist_contributions']
                        ]
                    
                    return result
                else:
                    return {
                        'prediction': outputs.cpu().numpy()
                    }
    
    def save_model(self, path: str):
        """Save fusion model."""
        if self.fusion_method == 'late_fusion' and self.meta_learner_type in ['xgboost', 'random_forest']:
            import joblib
            joblib.dump({
                'model': self.model,
                'scaler': self.scaler,
                'config': self.config,
                'is_fitted': self.is_fitted
            }, path)
        else:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'config': self.config,
                'model_type': type(self.model).__name__
            }, path)
    
    def load_model(self, path: str, specialist_dims: Dict[str, int]):
        """Load fusion model."""
        if self.fusion_method == 'late_fusion' and self.meta_learner_type in ['xgboost', 'random_forest']:
            import joblib
            checkpoint = joblib.load(path)
            self.model = checkpoint['model']
            self.scaler = checkpoint['scaler']
            self.config = checkpoint['config']
            self.is_fitted = checkpoint['is_fitted']
        else:
            checkpoint = torch.load(path, map_location=self.device)
            self.config = checkpoint['config']
            
            self.build_fusion_model(specialist_dims)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        return self.model


class FusionEvaluator:
    """Evaluate fusion model performance."""
    
    @staticmethod
    def calculate_fusion_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                               specialist_predictions: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Calculate comprehensive fusion metrics."""
        # Basic regression metrics
        mse = np.mean((y_true - y_pred) ** 2)
        mae = np.mean(np.abs(y_true - y_pred))
        
        # Correlation
        correlation = np.corrcoef(y_true, y_pred)[0, 1]
        if np.isnan(correlation):
            correlation = 0.0
        
        # Directional accuracy
        true_direction = np.sign(np.diff(y_true))
        pred_direction = np.sign(np.diff(y_pred))
        directional_accuracy = np.mean(true_direction == pred_direction)
        
        # Compare with individual specialists
        specialist_metrics = {}
        for name, specialist_pred in specialist_predictions.items():
            specialist_mse = np.mean((y_true - specialist_pred.flatten()) ** 2)
            specialist_metrics[f'{name}_mse'] = specialist_mse
            
            improvement = (specialist_mse - mse) / specialist_mse * 100
            specialist_metrics[f'{name}_improvement'] = improvement
        
        return {
            'fusion_mse': mse,
            'fusion_mae': mae,
            'fusion_correlation': correlation,
            'fusion_directional_accuracy': directional_accuracy,
            **specialist_metrics
        }
    
    @staticmethod
    def analyze_specialist_contributions(attention_weights: Optional[np.ndarray] = None,
                                       gate_weights: Optional[np.ndarray] = None,
                                       specialist_names: List[str] = None) -> Dict[str, float]:
        """Analyze how much each specialist contributes to final predictions."""
        results = {}
        
        if attention_weights is not None and specialist_names is not None:
            # Average attention weights across all predictions
            avg_attention = np.mean(attention_weights, axis=0)
            for i, name in enumerate(specialist_names):
                results[f'{name}_avg_attention'] = avg_attention[i] if i < len(avg_attention) else 0.0
        
        if gate_weights is not None and specialist_names is not None:
            # Average gate weights (for mixture of experts)
            avg_gates = np.mean(gate_weights, axis=0)
            for i, weight in enumerate(avg_gates):
                results[f'expert_{i}_avg_weight'] = weight
        
        return results
