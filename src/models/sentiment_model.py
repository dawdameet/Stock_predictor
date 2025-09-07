"""
Sentiment/News Model - FinBERT-based news sentiment analysis for stock prediction.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import logging

logger = logging.getLogger(__name__)


class FinBERTSentimentModel(nn.Module):
    """FinBERT-based sentiment analysis model."""
    
    def __init__(self, model_name: str = "ProsusAI/finbert", 
                 num_labels: int = 3, dropout: float = 0.1):
        super().__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits


class NewsAggregationModel(nn.Module):
    """Model to aggregate multiple news articles for stock prediction."""
    
    def __init__(self, sentiment_dim: int = 768, hidden_dim: int = 256,
                 output_dim: int = 1, max_articles: int = 20):
        super().__init__()
        
        self.max_articles = max_articles
        
        # Article-level processing
        self.article_encoder = nn.Sequential(
            nn.Linear(sentiment_dim + 4, hidden_dim),  # +4 for metadata features
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        # Attention mechanism for article aggregation
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim // 2,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Final prediction layer
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 4, output_dim)
        )
        
    def forward(self, article_embeddings, article_metadata, attention_mask=None):
        """
        Args:
            article_embeddings: (batch_size, max_articles, sentiment_dim)
            article_metadata: (batch_size, max_articles, 4) - relevance, recency, source_credibility, sentiment_confidence
            attention_mask: (batch_size, max_articles)
        """
        batch_size, num_articles, _ = article_embeddings.shape
        
        # Combine embeddings with metadata
        combined_features = torch.cat([article_embeddings, article_metadata], dim=-1)
        
        # Encode each article
        article_encoded = self.article_encoder(combined_features)
        
        # Apply attention to aggregate articles
        if attention_mask is not None:
            # Convert attention mask for multihead attention
            attention_mask = attention_mask.unsqueeze(1).repeat(1, num_articles, 1)
            attention_mask = attention_mask.float().masked_fill(attention_mask == 0, float('-inf'))
        
        attended_output, attention_weights = self.attention(
            article_encoded, article_encoded, article_encoded,
            attn_mask=attention_mask
        )
        
        # Global pooling
        if attention_mask is not None:
            # Masked average pooling
            mask_expanded = (attention_mask != float('-inf')).float().unsqueeze(-1)
            pooled = (attended_output * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1)
        else:
            pooled = attended_output.mean(dim=1)
        
        # Final prediction
        output = self.predictor(pooled)
        
        return output, attention_weights


class SentimentPredictor:
    """High-level interface for sentiment-based stock prediction."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load tokenizer and sentiment model
        model_name = config.get('model_name', 'ProsusAI/finbert')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.sentiment_model.to(self.device)
        
        # News aggregation model
        self.aggregation_model = None
        
    def build_aggregation_model(self, sentiment_dim: int = 768):
        """Build the news aggregation model."""
        self.aggregation_model = NewsAggregationModel(
            sentiment_dim=sentiment_dim,
            hidden_dim=self.config.get('hidden_dim', 256),
            max_articles=self.config.get('max_articles', 20)
        ).to(self.device)
        
        return self.aggregation_model
    
    def extract_sentiment_features(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Extract sentiment features from text using FinBERT."""
        if not texts:
            return {'embeddings': torch.zeros(0, 768), 'sentiments': torch.zeros(0, 3)}
        
        # Tokenize texts
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        ).to(self.device)
        
        self.sentiment_model.eval()
        with torch.no_grad():
            outputs = self.sentiment_model(**inputs, output_hidden_states=True)
            
            # Get embeddings from last hidden state
            embeddings = outputs.hidden_states[-1][:, 0, :]  # CLS token
            
            # Get sentiment probabilities
            sentiment_probs = torch.softmax(outputs.logits, dim=-1)
        
        return {
            'embeddings': embeddings.cpu(),
            'sentiments': sentiment_probs.cpu()
        }
    
    def prepare_news_data(self, news_df: pd.DataFrame, 
                         time_window: str = '1H') -> Dict[str, torch.Tensor]:
        """Prepare news data for model input."""
        if news_df.empty:
            return self._empty_news_batch()
        
        # Group news by time windows
        news_grouped = news_df.groupby(pd.Grouper(freq=time_window))
        
        batch_data = []
        
        for timestamp, group in news_grouped:
            if group.empty:
                continue
                
            # Extract text features
            headlines = group['headline'].fillna('').tolist()
            summaries = group['summary'].fillna('').tolist()
            
            # Combine headline and summary
            combined_texts = [f"{h} {s}" for h, s in zip(headlines, summaries)]
            
            if not combined_texts:
                continue
            
            # Get sentiment features
            sentiment_features = self.extract_sentiment_features(combined_texts)
            
            # Prepare metadata features
            metadata = self._prepare_metadata(group)
            
            # Pad or truncate to max_articles
            max_articles = self.config.get('max_articles', 20)
            embeddings = sentiment_features['embeddings']
            
            if len(embeddings) > max_articles:
                # Keep most relevant articles
                relevance_scores = group['relevance'].values
                top_indices = np.argsort(relevance_scores)[-max_articles:]
                embeddings = embeddings[top_indices]
                metadata = metadata[top_indices]
            elif len(embeddings) < max_articles:
                # Pad with zeros
                padding_size = max_articles - len(embeddings)
                embedding_dim = embeddings.shape[1]
                
                embeddings = torch.cat([
                    embeddings,
                    torch.zeros(padding_size, embedding_dim)
                ], dim=0)
                
                metadata = torch.cat([
                    metadata,
                    torch.zeros(padding_size, metadata.shape[1])
                ], dim=0)
            
            batch_data.append({
                'timestamp': timestamp,
                'embeddings': embeddings,
                'metadata': metadata,
                'attention_mask': torch.ones(len(embeddings)) if len(embeddings) <= max_articles 
                                else torch.cat([torch.ones(max_articles), torch.zeros(padding_size)])
            })
        
        if not batch_data:
            return self._empty_news_batch()
        
        # Stack into batches
        return {
            'timestamps': [item['timestamp'] for item in batch_data],
            'embeddings': torch.stack([item['embeddings'] for item in batch_data]),
            'metadata': torch.stack([item['metadata'] for item in batch_data]),
            'attention_masks': torch.stack([item['attention_mask'] for item in batch_data])
        }
    
    def _prepare_metadata(self, news_group: pd.DataFrame) -> torch.Tensor:
        """Prepare metadata features for news articles."""
        # Calculate recency (hours since publication)
        current_time = pd.Timestamp.now()
        recency = (current_time - news_group.index).total_seconds() / 3600
        recency = np.clip(recency / 24, 0, 7)  # Normalize to 0-7 days
        
        # Get relevance scores
        relevance = news_group['relevance'].fillna(0.5).values
        
        # Simple source credibility (can be enhanced with a lookup table)
        source_credibility = np.ones(len(news_group)) * 0.5  # Default credibility
        
        # Sentiment confidence (can be derived from sentiment model outputs)
        sentiment_confidence = np.ones(len(news_group)) * 0.7  # Default confidence
        
        metadata = np.column_stack([relevance, recency, source_credibility, sentiment_confidence])
        return torch.FloatTensor(metadata)
    
    def _empty_news_batch(self) -> Dict[str, torch.Tensor]:
        """Return empty batch for when no news data is available."""
        max_articles = self.config.get('max_articles', 20)
        return {
            'timestamps': [],
            'embeddings': torch.zeros(1, max_articles, 768),
            'metadata': torch.zeros(1, max_articles, 4),
            'attention_masks': torch.zeros(1, max_articles)
        }
    
    def train_step(self, news_batch: Dict[str, torch.Tensor], 
                  targets: torch.Tensor, optimizer: torch.optim.Optimizer,
                  criterion: nn.Module) -> float:
        """Single training step for sentiment model."""
        if self.aggregation_model is None:
            raise ValueError("Aggregation model not built. Call build_aggregation_model first.")
        
        self.aggregation_model.train()
        optimizer.zero_grad()
        
        embeddings = news_batch['embeddings'].to(self.device)
        metadata = news_batch['metadata'].to(self.device)
        attention_masks = news_batch['attention_masks'].to(self.device)
        targets = targets.to(self.device)
        
        predictions, attention_weights = self.aggregation_model(
            embeddings, metadata, attention_masks
        )
        
        loss = criterion(predictions.squeeze(), targets)
        loss.backward()
        optimizer.step()
        
        return loss.item()
    
    def predict(self, news_batch: Dict[str, torch.Tensor]) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions from news data."""
        if self.aggregation_model is None:
            raise ValueError("Aggregation model not built. Call build_aggregation_model first.")
        
        self.aggregation_model.eval()
        
        with torch.no_grad():
            embeddings = news_batch['embeddings'].to(self.device)
            metadata = news_batch['metadata'].to(self.device)
            attention_masks = news_batch['attention_masks'].to(self.device)
            
            predictions, attention_weights = self.aggregation_model(
                embeddings, metadata, attention_masks
            )
            
            return predictions.cpu().numpy(), attention_weights.cpu().numpy()
    
    def save_model(self, path: str):
        """Save model state."""
        if self.aggregation_model is None:
            raise ValueError("No model to save")
        
        torch.save({
            'aggregation_model_state_dict': self.aggregation_model.state_dict(),
            'config': self.config
        }, path)
    
    def load_model(self, path: str):
        """Load model state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.config = checkpoint['config']
        
        self.build_aggregation_model()
        self.aggregation_model.load_state_dict(checkpoint['aggregation_model_state_dict'])
        
        return self.aggregation_model


class SentimentModelEvaluator:
    """Evaluate sentiment model performance."""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate sentiment prediction metrics."""
        # Regression metrics
        mse = np.mean((y_true - y_pred) ** 2)
        mae = np.mean(np.abs(y_true - y_pred))
        
        # Correlation
        correlation = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else 0.0
        
        # Directional accuracy
        true_direction = np.sign(y_true)
        pred_direction = np.sign(y_pred)
        directional_accuracy = np.mean(true_direction == pred_direction)
        
        return {
            'mse': mse,
            'mae': mae,
            'correlation': correlation if not np.isnan(correlation) else 0.0,
            'directional_accuracy': directional_accuracy
        }
    
    @staticmethod
    def analyze_attention_weights(attention_weights: np.ndarray, 
                                news_data: List[Dict]) -> Dict[str, float]:
        """Analyze attention weights to understand model focus."""
        if len(attention_weights) == 0 or len(news_data) == 0:
            return {'avg_attention_entropy': 0.0}
        
        # Calculate attention entropy (higher = more distributed attention)
        attention_entropy = []
        for weights in attention_weights:
            # Normalize weights
            weights = weights / (weights.sum() + 1e-8)
            entropy = -np.sum(weights * np.log(weights + 1e-8))
            attention_entropy.append(entropy)
        
        return {
            'avg_attention_entropy': np.mean(attention_entropy)
        }
