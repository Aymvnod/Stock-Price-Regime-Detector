# 📈 Stock Price Regime Detector

An interactive web app that uses unsupervised machine learning to detect hidden **market regimes** in historical stock and ETF price data — and shows how a simple adaptive strategy responds to them.

Built as a quant finance / data science portfolio project.

---

## Demo

| Price with Regime Overlay | Cumulative Returns |
|:---:|:---:|
| Coloured bands show detected regimes on the price chart | Adaptive strategy vs buy-and-hold comparison |

---

## What Are Market Regimes?

Financial markets do not behave the same way all the time. Practitioners observe that markets tend to cycle through distinct *regimes* — persistent states that last weeks or months — each with its own risk and return characteristics:

| Regime | Characteristics | Typical Strategy |
|--------|----------------|-----------------|
| **Trending 📈** | Strong directional momentum, low mean-reversion, positive returns | Trend-following, momentum |
| **Mean-Reverting 🔄** | Low volatility, range-bound, oscillates around a mean | Mean-reversion, pairs trading |
| **High-Volatility ⚡** | Elevated uncertainty, sharp moves, frequent drawdowns | Reduce exposure, hedge, go to cash |

Detecting these regimes can help traders and risk managers adapt their exposure rather than applying a one-size-fits-all rule.

---

## How It Works

### 1. Data

Historical OHLCV price data is downloaded from Yahoo Finance using `yfinance`. All prices are split/dividend adjusted.

### 2. Feature Engineering

Five daily features are computed from the closing price:

| Feature | Formula | What It Captures |
|---------|---------|-----------------|
| `rolling_vol` | Rolling std of log-returns × √252 | Annualised realised volatility |
| `rolling_return` | Rolling mean of log-returns × 252 | Annualised return over recent window |
| `ma_signal` | (Price − N-day MA) / N-day MA | Trend strength (distance from moving average) |
| `momentum` | log(Pₜ / Pₜ₋ₙ) | Recent directional momentum |
| `drawdown` | (Price − Rolling Max) / Rolling Max | Proximity to recent high (risk gauge) |

The short window (`vol_window`, default 20 days) controls the first four features.  
The long window (`trend_window`, default 50 days) controls the MA signal and drawdown.

### 3. Clustering

Features are **standardised** (zero mean, unit variance) so no single feature dominates. Then one of two unsupervised models clusters each trading day:

#### K-Means (recommended for beginners)
- Assigns each day to the nearest cluster centroid
- Fast, deterministic (fixed random seed), easy to explain
- Best for well-separated regimes

#### GMM — Gaussian Mixture Model (advanced)
- Models each cluster as a multivariate Gaussian distribution
- Soft probabilistic assignment (each day has a probability of belonging to each regime)
- Better when regimes overlap in feature space
- Slightly slower; 5 random initialisations for stability

### 4. Regime Labelling

Raw cluster IDs (0, 1, 2 …) are translated to meaningful names using the cluster centroids:

1. **Highest mean `rolling_vol`** → `High-Volatility ⚡`
2. **Highest composite trend score** (`rolling_return + ma_signal`) among the rest → `Trending 📈`
3. **Remaining cluster(s)** → `Mean-Reverting 🔄`

This heuristic matches financial intuition and requires no labelled data.

### 5. Adaptive Strategy

The strategy sizes positions based on the **previous day's** detected regime (strict look-ahead avoidance):

```
Strategy Returnₜ = Positionₜ₋₁ × Log Returnₜ
```

| Regime | Position |
|--------|:--------:|
| Trending 📈 | 100% long |
| Mean-Reverting 🔄 | 50% long |
| High-Volatility ⚡ | 10% long (near-cash) |

This is a simplified illustration — not a tradeable system — but it demonstrates how regime awareness can reduce drawdowns during volatile periods.

---

## Project Structure

```
stock-price-regime-detector/
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── .streamlit/
    └── config.toml      # Dark mode theme configuration
```

---

## Quick Start

### Prerequisites

- Python 3.9 or higher
- pip

### Installation

```bash
# Clone or download the repository
git clone https://github.com/YOUR_USERNAME/stock-price-regime-detector.git
cd stock-price-regime-detector

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

---

## Configuration

All parameters are adjustable in the sidebar:

| Parameter | Default | Description |
|-----------|---------|-------------|
| Ticker | `SPY` | Any Yahoo Finance ticker |
| Start Date | 2018-01-01 | Historical start |
| End Date | Today | Historical end |
| Clustering Algorithm | K-Means | K-Means or GMM |
| Number of Regimes | 3 | 2–5 regimes |
| Short Window | 20 days | Volatility/return/momentum window |
| Long Window | 50 days | Moving average / drawdown window |

---

## Example Tickers to Try

| Ticker | Asset | Why It's Interesting |
|--------|-------|----------------------|
| `SPY` | S&P 500 ETF | Clear 2020 crash + recovery regime shifts |
| `QQQ` | Nasdaq-100 ETF | Tech cycle, 2022 bear market |
| `GLD` | Gold ETF | Safe-haven dynamics, low equity correlation |
| `BTC-USD` | Bitcoin | Extreme volatility regimes, crypto cycles |
| `AAPL` | Apple Inc. | Individual stock with earnings-driven regimes |
| `NVDA` | NVIDIA | AI-boom momentum shifts |
| `TSLA` | Tesla | High-volatility, meme-stock dynamics |
| `TLT` | 20+ Year Treasury ETF | Rate-cycle driven regimes |

**Tip:** Use `SPY` from 2015–present with 3 regimes and the default windows for the clearest regime separation.

---

## Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| `streamlit` | ≥ 1.32 | Web application framework |
| `yfinance` | ≥ 0.2.40 | Yahoo Finance data download |
| `pandas` | ≥ 2.1 | Time-series data manipulation |
| `numpy` | ≥ 1.26 | Numerical computation |
| `scikit-learn` | ≥ 1.4 | K-Means, GMM, StandardScaler |
| `plotly` | ≥ 5.19 | Interactive dark-theme charts |

---

## Limitations

This is an educational prototype. Before drawing any conclusions, be aware of:

1. **Hindsight bias** — Regimes are labelled using the full history. In live trading you only see the current regime, and the model would need to be retrained or updated continuously.

2. **Regime instability** — Clustering is sensitive to the chosen features, windows, and number of clusters. Small changes can produce different regime boundaries.

3. **Simplified strategy** — The adaptive strategy uses fixed position sizes (100% / 50% / 10%). A real system would also account for transaction costs, slippage, leverage limits, and risk constraints.

4. **Backtest overfitting** — The strategy parameters are not optimised, but if you tune them to look good in-sample, out-of-sample performance will degrade.

5. **Data quality** — Yahoo Finance data can have gaps, errors around corporate events, and limited history for some tickers.

6. **No regime probability** — The app shows hard regime assignments. GMM provides probabilities, but these are not currently displayed.

7. **Stationarity assumption** — The clustering assumes feature distributions are roughly stationary over the selected period. Very long periods or structural breaks can confuse the model.

---

## Potential Extensions

- **Online / rolling regime detection** — Retrain the model on a rolling window and track regime transitions in real time.
- **More features** — Add volume, VIX, yield curve slope, or cross-asset signals.
- **Hidden Markov Models (HMM)** — Explicitly model regime transitions with probabilities using `hmmlearn`.
- **Regime probability display** — Show GMM posterior probabilities as a stacked area chart.
- **Alerts** — Notify when a regime transition is detected.
- **Multi-asset regimes** — Detect regimes across a portfolio of assets simultaneously.

---

## Disclaimer

> **This project is for educational and research purposes only.**
> It does not constitute financial advice, investment recommendations, or trading signals.
> Backtested performance is hypothetical and does not guarantee future results.
> Markets are complex and unpredictable. Always consult a qualified financial professional
> before making any investment decisions.

---

## License

MIT License — free to use, modify, and distribute with attribution.

---

*Built with Python · Streamlit · scikit-learn · Plotly*
