"""
Stock Price Regime Detector
============================
Unsupervised ML (K-Means / GMM) to classify historical market conditions into
meaningful regimes: Trending, Mean-Reverting, and High-Volatility.

Run:  streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────────────────────────────────────
# Page config  (must be the first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Market Regime Detector",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — dark dashboard aesthetic
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Metric cards */
    div[data-testid="metric-container"] {
        background-color: #1a1f2e;
        border: 1px solid #2d3748;
        border-radius: 8px;
        padding: 14px 18px;
    }
    div[data-testid="metric-container"] label {
        color: #8892a4 !important;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    div[data-testid="stMetricValue"] {
        color: #e2e8f0 !important;
        font-size: 20px;
        font-weight: 600;
    }
    div[data-testid="stMetricDelta"] { font-size: 13px; }

    /* Section headers */
    .section-header {
        font-size: 17px;
        font-weight: 600;
        color: #e2e8f0;
        margin: 28px 0 10px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid #2d3748;
    }

    /* Disclaimer box */
    .disclaimer {
        background-color: #1a1f2e;
        border: 1px solid #2d3748;
        border-left: 4px solid #f5a623;
        border-radius: 6px;
        padding: 14px 18px;
        margin-top: 20px;
        font-size: 13px;
        color: #a0aec0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0f1117;
        border-right: 1px solid #2d3748;
    }

    hr { border-color: #2d3748 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Colour palette — dark-mode friendly, finance dashboard feel
REGIME_COLORS = {
    "Trending 📈":        "#00c896",   # emerald green
    "Mean-Reverting 🔄":  "#4a90e2",   # steel blue
    "High-Volatility ⚡": "#e05252",   # soft red
    "Regime 4":           "#f5a623",   # amber
    "Regime 5":           "#9b59b6",   # violet
}

PLOTLY_TEMPLATE = "plotly_dark"
TRANSPARENT     = "rgba(0,0,0,0)"     # blends with Streamlit's dark background


# ─────────────────────────────────────────────────────────────────────────────
# Data layer
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def fetch_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download adjusted OHLCV data from Yahoo Finance and return a clean DataFrame."""
    try:
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    except Exception:
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    # Flatten multi-level columns that newer yfinance versions may produce
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Close", "High", "Low", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def compute_features(
    df: pd.DataFrame,
    vol_window: int = 20,
    trend_window: int = 50,
) -> pd.DataFrame:
    """
    Build the five features the clustering model uses.

    rolling_vol    – Annualised realised volatility.  High → uncertain market.
    rolling_return – Annualised rolling mean return.  Positive → uptrend.
    ma_signal      – Price distance from its N-day MA, normalised.  Measures trend strength.
    momentum       – Log-return over the vol_window.  Captures recent price direction.
    drawdown       – Rolling drawdown from the trend_window-day high.  Risk gauge.
    """
    close   = df["Close"].squeeze()
    returns = np.log(close / close.shift(1))

    rolling_vol    = returns.rolling(vol_window).std() * np.sqrt(252)
    rolling_return = returns.rolling(vol_window).mean() * 252

    ma        = close.rolling(trend_window).mean()
    ma_signal = (close - ma) / ma                      # z-like distance from trend

    momentum = np.log(close / close.shift(vol_window)) # vol_window-day log momentum

    roll_max = close.rolling(trend_window).max()
    drawdown = (close - roll_max) / roll_max            # always ≤ 0

    features = pd.DataFrame(
        {
            "rolling_vol":    rolling_vol,
            "rolling_return": rolling_return,
            "ma_signal":      ma_signal,
            "momentum":       momentum,
            "drawdown":       drawdown,
            "returns":        returns,
        },
        index=df.index,
    )
    return features.dropna()


# ─────────────────────────────────────────────────────────────────────────────
# Clustering
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = ["rolling_vol", "rolling_return", "ma_signal", "momentum", "drawdown"]


def fit_regimes(features: pd.DataFrame, n_regimes: int, model_type: str) -> np.ndarray:
    """
    Standardise the five features, then cluster each trading day.

    K-Means → hard assignment (fast, deterministic with fixed seed).
    GMM     → soft / probabilistic assignment (richer covariance structure).
    """
    X = features[FEATURE_COLS].values
    X_scaled = StandardScaler().fit_transform(X)

    if model_type == "K-Means":
        model  = KMeans(n_clusters=n_regimes, random_state=42, n_init=15)
        labels = model.fit_predict(X_scaled)
    else:
        model  = GaussianMixture(n_components=n_regimes, random_state=42, n_init=5)
        model.fit(X_scaled)
        labels = model.predict(X_scaled)

    return labels


def label_regimes(features: pd.DataFrame, raw_labels: np.ndarray, n_regimes: int) -> dict:
    """
    Map raw integer cluster IDs to human-readable regime names.

    Heuristic:
      1. Cluster with the highest mean rolling_vol  → "High-Volatility ⚡"
      2. Of the remainder, highest (rolling_return + ma_signal) → "Trending 📈"
      3. Remaining cluster(s) → "Mean-Reverting 🔄" (then Regime 4, 5 …)

    This matches intuition: volatile markets have high vol, trending markets have
    positive momentum + positive MA signal, and quiet range-bound markets have neither.
    """
    means      = {}
    for cid in range(n_regimes):
        mask       = raw_labels == cid
        means[cid] = features.loc[mask, FEATURE_COLS].mean()

    cluster_df = pd.DataFrame(means).T
    label_map  = {}
    assigned   = set()

    # Step 1 — highest vol cluster
    hv_id           = cluster_df["rolling_vol"].idxmax()
    label_map[hv_id] = "High-Volatility ⚡"
    assigned.add(hv_id)

    # Step 2 — best trend cluster among the rest
    remaining = [c for c in range(n_regimes) if c not in assigned]
    if remaining:
        score         = cluster_df.loc[remaining, "rolling_return"] + cluster_df.loc[remaining, "ma_signal"]
        trend_id      = score.idxmax()
        label_map[trend_id] = "Trending 📈"
        assigned.add(trend_id)

    # Step 3 — everything else
    extra = ["Mean-Reverting 🔄", "Regime 4", "Regime 5"]
    idx   = 0
    for c in range(n_regimes):
        if c not in assigned:
            label_map[c] = extra[idx]
            idx += 1

    return label_map


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────

def compute_regime_stats(features: pd.DataFrame, regime_col: pd.Series) -> pd.DataFrame:
    """Return a summary table of risk/return metrics for each detected regime."""
    total_days = len(regime_col)
    rows       = []

    for regime in sorted(regime_col.unique()):
        mask = regime_col == regime
        rets = features.loc[mask, "returns"].dropna()

        ann_ret = rets.mean() * 252
        ann_vol = rets.std() * np.sqrt(252)
        sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0.0

        cum      = (1 + rets).cumprod()
        roll_max = cum.cummax()
        max_dd   = ((cum - roll_max) / roll_max).min()

        rows.append({
            "Regime":          regime,
            "Avg Daily Ret":   f"{rets.mean()*100:.3f}%",
            "Ann. Return":     f"{ann_ret*100:.1f}%",
            "Ann. Volatility": f"{ann_vol*100:.1f}%",
            "Sharpe Ratio":    f"{sharpe:.2f}",
            "Max Drawdown":    f"{max_dd*100:.1f}%",
            "% of Time":       f"{mask.sum()/total_days*100:.1f}%",
        })

    return pd.DataFrame(rows).set_index("Regime")


def compute_performance_metrics(returns: pd.Series, label: str) -> dict:
    """Standard annualised performance metrics for a return series."""
    ann_ret = returns.mean() * 252
    ann_vol = returns.std() * np.sqrt(252)
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0.0

    cum      = (1 + returns).cumprod()
    roll_max = cum.cummax()
    max_dd   = ((cum - roll_max) / roll_max).min()

    return {
        "label":        label,
        "Total Return": cum.iloc[-1] - 1,
        "Ann. Return":  ann_ret,
        "Ann. Vol":     ann_vol,
        "Sharpe":       sharpe,
        "Max Drawdown": max_dd,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Adaptive strategy
# ─────────────────────────────────────────────────────────────────────────────

# Position sizes per regime — the core of the adaptive rule
POSITION_MAP = {
    "Trending 📈":        1.00,   # fully long, ride the trend
    "Mean-Reverting 🔄":  0.50,   # half exposure, range-bound market
    "High-Volatility ⚡": 0.10,   # near-cash, protect capital
    "Regime 4":           0.50,
    "Regime 5":           0.50,
}


def build_adaptive_strategy(features: pd.DataFrame, regime_col: pd.Series) -> pd.DataFrame:
    """
    Construct a simple regime-adaptive strategy.

    Key design choice: position is set using the *previous day's* regime so
    that today's signal can only use information available yesterday (no
    look-ahead bias).

    Strategy return = position × today's log return.
    """
    df = pd.DataFrame(
        {"returns": features["returns"], "regime": regime_col},
        index=features.index,
    )
    df["position"]        = df["regime"].shift(1).map(POSITION_MAP).fillna(0.5)
    df["strategy_return"] = df["position"] * df["returns"]
    df["bh_return"]       = df["returns"]

    df["strategy_cumret"] = (1 + df["strategy_return"]).cumprod() - 1
    df["bh_cumret"]       = (1 + df["bh_return"]).cumprod() - 1
    return df.dropna(subset=["strategy_return", "bh_return"])


# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────

def _base_layout(**kwargs) -> dict:
    """Shared layout defaults for all Plotly figures."""
    return dict(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=TRANSPARENT,
        margin=dict(l=0, r=0, t=48, b=0),
        **kwargs,
    )


def chart_price_regimes(df_price: pd.DataFrame, regime_col: pd.Series, ticker: str) -> go.Figure:
    """Price line chart with semi-transparent coloured bands for each regime."""
    fig = go.Figure()

    # Main price line
    fig.add_trace(go.Scatter(
        x=df_price.index,
        y=df_price["Close"].squeeze(),
        mode="lines",
        name=ticker,
        line=dict(color="#e2e8f0", width=1.5),
        hovertemplate="%{x|%Y-%m-%d}<br>$%{y:.2f}<extra></extra>",
    ))

    # Build contiguous regime blocks for vrect
    regimes = regime_col.values
    dates   = regime_col.index
    blocks  = []
    s       = 0
    for i in range(1, len(regimes)):
        if regimes[i] != regimes[i - 1]:
            blocks.append((dates[s], dates[i - 1], regimes[s]))
            s = i
    blocks.append((dates[s], dates[-1], regimes[s]))

    for (x0, x1, regime) in blocks:
        fig.add_vrect(
            x0=x0, x1=x1,
            fillcolor=REGIME_COLORS.get(regime, "#888"),
            opacity=0.13,
            layer="below",
            line_width=0,
        )

    # Invisible traces for the legend
    for regime, color in REGIME_COLORS.items():
        if regime in regime_col.values:
            fig.add_trace(go.Scatter(
                x=[None], y=[None],
                mode="markers",
                marker=dict(size=10, color=color, symbol="square"),
                name=regime,
            ))

    fig.update_layout(
        **_base_layout(height=430),
        title=f"{ticker} — Price with Detected Regimes",
        xaxis=dict(title="Date", showgrid=False),
        yaxis=dict(title="Price (USD)", showgrid=True, gridcolor="#2d3748"),
        hovermode="x unified",
    )
    return fig


def chart_regime_timeline(regime_col: pd.Series) -> go.Figure:
    """Scatter timeline: one dot per day, coloured by regime."""
    fig = go.Figure()
    for regime, color in REGIME_COLORS.items():
        if regime not in regime_col.values:
            continue
        mask = regime_col == regime
        fig.add_trace(go.Scatter(
            x=regime_col.index[mask],
            y=[regime] * mask.sum(),
            mode="markers",
            marker=dict(color=color, size=5, symbol="square"),
            name=regime,
            showlegend=False,
            hovertemplate=f"{regime}<br>%{{x|%Y-%m-%d}}<extra></extra>",
        ))

    fig.update_layout(
        **_base_layout(height=260),
        title="Regime Timeline",
        xaxis=dict(title="Date", showgrid=False),
        yaxis=dict(showgrid=False),
    )
    return fig


def chart_regime_donut(regime_col: pd.Series) -> go.Figure:
    """Donut chart: fraction of trading days in each regime."""
    counts = regime_col.value_counts()
    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.52,
        marker=dict(colors=[REGIME_COLORS.get(r, "#888") for r in counts.index]),
        textinfo="label+percent",
        textfont=dict(size=11),
        hovertemplate="%{label}<br>%{value} days (%{percent})<extra></extra>",
    ))
    fig.update_layout(
        **_base_layout(height=290),
        title="Time Spent in Each Regime",
        showlegend=False,
    )
    return fig


def chart_cumulative_returns(strategy_df: pd.DataFrame) -> go.Figure:
    """Overlay: adaptive strategy vs buy-and-hold cumulative return."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=strategy_df.index,
        y=strategy_df["strategy_cumret"] * 100,
        mode="lines",
        name="Adaptive Strategy",
        line=dict(color="#00c896", width=2),
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:.1f}%<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=strategy_df.index,
        y=strategy_df["bh_cumret"] * 100,
        mode="lines",
        name="Buy & Hold",
        line=dict(color="#4a90e2", width=2, dash="dash"),
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:.1f}%<extra></extra>",
    ))
    fig.add_hline(y=0, line_color="#2d3748", line_width=1)

    fig.update_layout(
        **_base_layout(height=400),
        title="Cumulative Returns — Adaptive Strategy vs Buy & Hold",
        xaxis=dict(title="Date", showgrid=False),
        yaxis=dict(title="Return (%)", showgrid=True, gridcolor="#2d3748"),
        hovermode="x unified",
        legend=dict(x=0.02, y=0.97),
    )
    return fig


def chart_feature_distributions(features: pd.DataFrame, regime_col: pd.Series) -> go.Figure:
    """Box plots of key features split by regime — validates cluster separation."""
    display = {
        "rolling_vol":    "Rolling Vol",
        "rolling_return": "Rolling Return",
        "momentum":       "Momentum",
        "ma_signal":      "MA Signal",
    }
    fig = make_subplots(rows=1, cols=len(display), subplot_titles=list(display.values()))

    for col_i, (feat, label) in enumerate(display.items(), 1):
        for regime, color in REGIME_COLORS.items():
            if regime not in regime_col.values:
                continue
            mask = regime_col == regime
            fig.add_trace(
                go.Box(
                    y=features.loc[mask, feat],
                    name=regime,
                    marker_color=color,
                    showlegend=(col_i == 1),
                    boxmean=True,
                ),
                row=1, col=col_i,
            )

    fig.update_layout(
        **_base_layout(height=370),
        title="Feature Distributions by Regime",
        boxmode="group",
    )
    return fig


def chart_rolling_volatility(features: pd.DataFrame, regime_col: pd.Series) -> go.Figure:
    """Rolling volatility line with regime colour markers underneath."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=features.index,
        y=features["rolling_vol"] * 100,
        mode="lines",
        name="Rolling Vol",
        line=dict(color="#e2e8f0", width=1.5),
        hovertemplate="%{x|%Y-%m-%d}<br>Vol: %{y:.1f}%<extra></extra>",
    ))

    # Colour the bottom strip by regime
    for regime, color in REGIME_COLORS.items():
        if regime not in regime_col.values:
            continue
        mask = regime_col == regime
        fig.add_trace(go.Scatter(
            x=features.index[mask],
            y=[0] * mask.sum(),
            mode="markers",
            marker=dict(color=color, size=3, symbol="square"),
            name=regime,
            showlegend=False,
            hoverinfo="skip",
        ))

    fig.update_layout(
        **_base_layout(height=280),
        title="Annualised Rolling Volatility",
        xaxis=dict(title="Date", showgrid=False),
        yaxis=dict(title="Volatility (%)", showgrid=True, gridcolor="#2d3748"),
        hovermode="x unified",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    ticker = st.text_input(
        "Ticker Symbol",
        value="SPY",
        help="Any Yahoo Finance ticker: SPY, QQQ, AAPL, MSFT, TSLA, NVDA, GLD …",
    ).upper().strip()

    st.markdown("#### Date Range")
    col_a, col_b = st.columns(2)
    with col_a:
        start_date = st.date_input("Start", value=date(2018, 1, 1))
    with col_b:
        end_date = st.date_input("End", value=date.today())

    st.markdown("---")
    st.markdown("#### Model")

    model_type = st.selectbox(
        "Clustering Algorithm",
        ["K-Means", "GMM (Gaussian Mixture)"],
        help=(
            "**K-Means** — hard cluster assignment, fast, easy to explain.\n\n"
            "**GMM** — probabilistic soft assignment, richer covariance structure, "
            "slightly slower. Recommended when regimes overlap."
        ),
    )

    n_regimes = st.slider(
        "Number of Regimes",
        min_value=2, max_value=5, value=3,
        help="3 (Trending / Mean-Reverting / High-Volatility) is the recommended default.",
    )

    st.markdown("#### Feature Windows")
    vol_window = st.slider(
        "Short Window (days)",
        min_value=5, max_value=60, value=20,
        help="Used for rolling volatility, rolling return, and momentum.",
    )
    trend_window = st.slider(
        "Long Window (days)",
        min_value=20, max_value=200, value=50,
        help="Used for moving-average signal and drawdown calculation.",
    )

    run_btn = st.button("🚀  Detect Regimes", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("""
**Try these tickers**
- `SPY`  — S&P 500 ETF
- `QQQ`  — Nasdaq-100 ETF
- `GLD`  — Gold ETF
- `BTC-USD` — Bitcoin
- `AAPL`, `MSFT`, `NVDA`
- `TSLA`, `AMZN`, `GOOGL`
""")

    st.markdown("---")
    st.caption("⚠️ Educational purposes only — not financial advice.")


# ─────────────────────────────────────────────────────────────────────────────
# Main area
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("# 📈 Market Regime Detector")
st.markdown(
    "Detect hidden market regimes using unsupervised machine learning. "
    "Understand when markets are **trending**, **mean-reverting**, or in **high-volatility stress** — "
    "and see how a simple strategy adapts."
)
st.markdown("---")

# ── Landing state ─────────────────────────────────────────────────────────────

if not run_btn:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
**🔍 What it does**
- Downloads historical price data
- Engineers 5 financial features
- Clusters trading days into regimes
- Labels each regime meaningfully
        """)
    with c2:
        st.markdown("""
**📊 What you get**
- Price chart with regime overlay
- Regime timeline & distribution
- Per-regime risk/return stats
- Strategy backtest vs buy & hold
        """)
    with c3:
        st.markdown("""
**⚙️ How to use**
1. Enter a ticker (e.g. `SPY`)
2. Set your date range
3. Pick model & window sizes
4. Click **Detect Regimes**
        """)
    st.info("👈 Configure your settings in the sidebar, then click **Detect Regimes**.")
    st.stop()


# ── Data loading ──────────────────────────────────────────────────────────────

with st.spinner(f"Fetching **{ticker}** data from Yahoo Finance …"):
    df_raw = fetch_data(ticker, str(start_date), str(end_date))

if df_raw.empty:
    st.error(
        f"❌ Could not retrieve data for **{ticker}**. "
        "Please verify the ticker symbol and date range. "
        "Examples: `SPY`, `QQQ`, `AAPL`, `BTC-USD`."
    )
    st.stop()

if len(df_raw) < 120:
    st.warning(
        f"⚠️ Only **{len(df_raw)} trading days** found for **{ticker}**. "
        "Regime detection works best with at least 2 years of data. "
        "Consider extending the date range."
    )

# ── Feature engineering & clustering ─────────────────────────────────────────

with st.spinner("Engineering features and fitting clustering model …"):
    features = compute_features(df_raw, vol_window=vol_window, trend_window=trend_window)

if len(features) < 60:
    st.error(
        "❌ Not enough data after feature computation. "
        "Try a longer date range or smaller window sizes."
    )
    st.stop()

model_key  = "K-Means" if "K-Means" in model_type else "GMM"
raw_labels = fit_regimes(features, n_regimes=n_regimes, model_type=model_key)
label_map  = label_regimes(features, raw_labels, n_regimes=n_regimes)

features["regime"] = [label_map[lbl] for lbl in raw_labels]
regime_col  = features["regime"]
df_aligned  = df_raw.loc[features.index]


# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — Data overview
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="section-header">📋 Data Overview</div>', unsafe_allow_html=True)

close_series = df_aligned["Close"].squeeze()
total_return = (close_series.iloc[-1] / close_series.iloc[0] - 1) * 100

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric("Ticker", ticker)
with c2:
    st.metric("Trading Days", f"{len(df_aligned):,}")
with c3:
    st.metric("From", features.index[0].strftime("%Y-%m-%d"))
with c4:
    st.metric("Latest Price", f"${close_series.iloc[-1]:.2f}")
with c5:
    st.metric(
        "Period Return",
        f"{total_return:+.1f}%",
        delta=f"{total_return:+.1f}%",
    )

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — Price chart with regime overlay
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="section-header">📊 Price Chart with Regime Overlay</div>', unsafe_allow_html=True)
st.plotly_chart(
    chart_price_regimes(df_aligned, regime_col, ticker),
    use_container_width=True,
)

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — Timeline + donut
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="section-header">🗓️ Regime Timeline & Distribution</div>', unsafe_allow_html=True)

col_left, col_right = st.columns([3, 1])
with col_left:
    st.plotly_chart(chart_regime_timeline(regime_col), use_container_width=True)
with col_right:
    st.plotly_chart(chart_regime_donut(regime_col), use_container_width=True)

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — Rolling volatility
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="section-header">📉 Rolling Volatility</div>', unsafe_allow_html=True)
st.plotly_chart(chart_rolling_volatility(features, regime_col), use_container_width=True)
st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# Section 5 — Per-regime statistics
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="section-header">📈 Regime Statistics</div>', unsafe_allow_html=True)

regime_stats = compute_regime_stats(features, regime_col)
st.dataframe(regime_stats, use_container_width=True)

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# Section 6 — Feature distributions (collapsible)
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("🔬  Feature Distributions by Regime — Model Validation", expanded=False):
    st.markdown(
        "Well-separated box plots confirm the clustering found *distinct* regimes. "
        "Overlapping boxes mean the model may need more regimes or different window sizes."
    )
    st.plotly_chart(chart_feature_distributions(features, regime_col), use_container_width=True)

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# Section 7 — Adaptive strategy
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="section-header">⚡ Adaptive Strategy vs Buy & Hold</div>', unsafe_allow_html=True)

st.markdown("""
The strategy adjusts its **position size** based on the *previous day's* detected regime
(no look-ahead bias). The daily strategy return is simply:

> **Strategy Return = Position × Daily Log Return**

| Regime | Position | Rationale |
|--------|:--------:|-----------|
| Trending 📈 | **100%** long | Follow the trend with full exposure |
| Mean-Reverting 🔄 | **50%** long | Range-bound market — reduce directional bet |
| High-Volatility ⚡ | **10%** long | Risk-off; protect capital |
""")

strategy_df = build_adaptive_strategy(features, regime_col)
st.plotly_chart(chart_cumulative_returns(strategy_df), use_container_width=True)


# ── Performance comparison ────────────────────────────────────────────────────

st.markdown("#### Performance Metrics")

strat_m = compute_performance_metrics(strategy_df["strategy_return"], "Adaptive Strategy")
bh_m    = compute_performance_metrics(strategy_df["bh_return"], "Buy & Hold")

col_s, col_b = st.columns(2)

def _fmt(val: float, pct: bool = True) -> str:
    return f"{val*100:+.1f}%" if pct else f"{val:.2f}"

with col_s:
    st.markdown("**🟢 Adaptive Strategy**")
    st.metric("Total Return",    _fmt(strat_m["Total Return"]))
    st.metric("Ann. Return",     _fmt(strat_m["Ann. Return"]))
    st.metric("Ann. Volatility", _fmt(strat_m["Ann. Vol"]))
    st.metric("Sharpe Ratio",    _fmt(strat_m["Sharpe"], pct=False))
    st.metric("Max Drawdown",    _fmt(strat_m["Max Drawdown"]))

with col_b:
    st.markdown("**🔵 Buy & Hold**")
    st.metric("Total Return",    _fmt(bh_m["Total Return"]))
    st.metric("Ann. Return",     _fmt(bh_m["Ann. Return"]))
    st.metric("Ann. Volatility", _fmt(bh_m["Ann. Vol"]))
    st.metric("Sharpe Ratio",    _fmt(bh_m["Sharpe"], pct=False))
    st.metric("Max Drawdown",    _fmt(bh_m["Max Drawdown"]))

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# Footer — disclaimer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="disclaimer">
<strong>⚠️ Disclaimer — Educational Use Only</strong><br>
This application is a <strong>research and learning tool</strong>. It does not constitute
financial advice, investment recommendations, or trading signals of any kind.
Backtested results are hypothetical and do not guarantee future performance.
Market conditions change, and regime labels are a simplification of complex dynamics.
Always consult a qualified financial professional before making investment decisions.
</div>
""", unsafe_allow_html=True)

st.caption(
    f"Built with Streamlit · Data: Yahoo Finance · "
    f"Model: {model_type} · {n_regimes} regimes · "
    f"Windows: {vol_window}d / {trend_window}d"
)
