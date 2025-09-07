# Multi-Modal Stock Prediction System

A sophisticated stock prediction system that combines technical analysis, quantitative modeling, and sentiment analysis through specialist models with a fusion layer.

## 🏗️ Architecture Overview

### Specialist Models
1. **📈 Chart Prediction Model**: LSTM/Transformer for OHLCV data analysis
2. **📊 Quant/HFT Probability Model**: Order book and market microstructure analysis
3. **📰 Sentiment/News Model**: FinBERT-based news sentiment analysis

### Fusion Layer
Meta-learning approach that combines specialist outputs using attention mechanisms or ensemble methods.

## 🔌 Data Sources (Free APIs)

- **OHLCV Data**: Alpha Vantage, Finnhub, Twelve Data
- **Order Book**: Finnhub (limited), Polygon.io (limited free tier)
- **News & Sentiment**: Marketaux, Finnhub, EODHD, StockNewsAPI
- **Research Dataset**: FNSPID (29.7M stock records + 15.7M news)

## 🚀 Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up API Keys**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. **Run Data Collection**:
   ```bash
   python scripts/collect_data.py --symbol AAPL --days 30
   ```

4. **Train Models**:
   ```bash
   python train_specialists.py
   python train_fusion.py
   ```

5. **Make Predictions**:
   ```bash
   python predict.py --symbol AAPL
   ```

## 📁 Project Structure

```
├── data/                   # Raw and processed data
├── models/                 # Trained model artifacts
├── src/
│   ├── data/              # Data fetching and preprocessing
│   ├── models/            # Specialist model implementations
│   ├── fusion/            # Fusion layer implementation
│   └── utils/             # Utility functions
├── scripts/               # Training and evaluation scripts
├── notebooks/             # Jupyter notebooks for analysis
└── tests/                 # Unit tests
```

## 🎯 Features

- **Multi-source data integration** from free APIs
- **Modular specialist models** for different data types
- **Advanced fusion techniques** for combining predictions
- **Real-time prediction pipeline**
- **Comprehensive evaluation metrics**
- **Visualization dashboard**

## 📊 Performance Metrics

The system tracks multiple performance metrics:
- Directional accuracy
- Sharpe ratio
- Maximum drawdown
- Risk-adjusted returns
- Model confidence scores

## 🔧 Configuration

All models and data sources are configurable through YAML files in the `config/` directory.

## 📈 Supported Assets

Currently supports:
- US Stocks (NYSE, NASDAQ)
- Major indices (S&P 500, NASDAQ 100)
- Extensible to other markets

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details.
