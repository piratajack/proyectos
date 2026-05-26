# Multi-Timeframe Neural Network for Gold Trading (XAUUSD)

A deep learning model that classifies future price movements of XAUUSD (Gold) into three categories: **Bullish**, **Bearish**, or **Neutral**, using multi-timeframe technical analysis (5min, 15min, 30min).

---

## Overview

This project trains a fully connected neural network on multi-timeframe candlestick data enriched with technical indicators. The goal is to identify high-confidence directional moves (≥ N pips) within a configurable lookahead window.

**Key features:**
- Multi-timeframe feature engineering (5min base + 15min + 30min context)
- 3-class classification: Neutral / Strong Bullish / Strong Bearish
- Class imbalance handled via `compute_class_weight`
- Regularization: Dropout + BatchNormalization + L2
- Full training pipeline with EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint

---

## Model Architecture

```
Input (N features)
    │
Dense(128, ReLU) + L2
Dropout(0.35) + BatchNorm
    │
Dense(64, ReLU) + L2
Dropout(0.35) + BatchNorm
    │
Dense(32, ReLU)
Dropout(0.20)
    │
Dense(3, Softmax)  →  [Neutral, Bullish, Bearish]
```

---

## Technical Indicators Used

| Indicator | Timeframes |
|-----------|-----------|
| RSI (14) | 5min, 15min, 30min |
| Stochastic (14,3,3) | 5min, 15min, 30min |
| MACD (12,26,9) | 5min, 15min, 30min |
| ATR (14) | 5min, 15min, 30min |
| EMA 21 / EMA 50 | 5min, 15min, 30min |
| Candlestick structure | body %, upper/lower wick % |
| EMA slope | 3-bar pct change |
| Micro trend | Close > EMA21 |

---

## Label Generation

Labels are generated based on future price action within `LOOKAHEAD_BARS` candles:

- **Class 1 (Bullish):** `future_high - close >= PIPS_THRESHOLD × PIP_SIZE`
- **Class 2 (Bearish):** `close - future_low >= PIPS_THRESHOLD × PIP_SIZE`
- **Class 0 (Neutral):** Neither condition met, or both met simultaneously

Default parameters:
```python
PIPS_THRESHOLD = 50     # Minimum pip move to classify as directional
LOOKAHEAD_BARS = 5      # Forward window in 5min bars
PIP_SIZE = 0.01         # XAUUSD pip size
```

---

## Project Structure

```
├── train_model.py               # Main training script
├── requirements.txt             # Python dependencies
├── README.md
├── outputs/
│   ├── neural_network_3clases_mtf.keras   # Trained model
│   ├── data_scaler_3clases_mtf.joblib     # StandardScaler
│   └── feature_names_3clases.txt          # Feature list for inference
└── data/                        # Not included — add your own CSV files
    ├── GOLD#5.csv
    ├── GOLD#15.csv
    └── GOLD#30.csv
```

---

## Data Format

CSV files must follow this column structure (no header row):

```
Date, Time, Open, High, Low, Close, Volume
2024.01.02, 00:00, 2063.45, 2065.10, 2062.80, 2064.20, 1250
```

Compatible with MetaTrader 4/5 exported history files.

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/gold-trading-neural-network.git
cd gold-trading-neural-network
pip install -r requirements.txt
```

---

## Usage

1. Export XAUUSD history from MetaTrader as CSV for 5min, 15min, and 30min timeframes
2. Place files in the `data/` folder
3. Run training:

```bash
python train_model.py
```

The script will output:
- Trained model: `neural_network_3clases_mtf.keras`
- Scaler: `data_scaler_3clases_mtf.joblib`
- Feature names: `feature_names_3clases.txt`
- Classification report and confusion matrix in console

---

## Requirements

```
tensorflow>=2.12
pandas
numpy
pandas_ta
scikit-learn
joblib
```

---

## Results (Example Output)

```
Classification Report:
                  precision  recall  f1-score  support
NEUTRAL/WAIT       0.72      0.81     0.76     8240
STRONG BULLISH     0.61      0.48     0.54     1830
STRONG BEARISH     0.63      0.52     0.57     1750
```

> Note: Results vary significantly depending on the date range, PIPS_THRESHOLD, and LOOKAHEAD_BARS settings.

---

## Configuration

Key parameters to tune in `train_model.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `PIPS_THRESHOLD` | 50 | Minimum pip movement to label as directional |
| `LOOKAHEAD_BARS` | 5 | Number of future 5min bars to evaluate |
| `PIP_SIZE` | 0.01 | Pip value for XAUUSD |

For higher-confidence signals, increase `PIPS_THRESHOLD` to 100–200 pips at the cost of fewer labeled examples.

---

## Author

**Omar Alejandro Rivera Molina**  
Systems Engineer | Python Developer | Quantitative Finance  
📧 omaralejandrorivera07@gmail.com

Specialization: Algorithmic trading, ML-based financial models, AWS deployment, risk analysis.

---

## Disclaimer

This project is for educational and research purposes only. It does not constitute financial advice. Past model performance on historical data does not guarantee future results in live trading.
