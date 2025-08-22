#!/usr/bin/env python3
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st

# =========================
# Utilities
# =========================

@st.cache_data(ttl=60*15, show_spinner=False)
def download_price_series(ticker: str, start: str | None, end: str | None) -> pd.Series:
    df = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=True,   # 'Close' will be adjusted
        group_by="column"
    )
    if df is None or df.empty:
        return pd.Series(dtype=float)
    col = "Close" if "Close" in df.columns else "Adj Close"
    s = df[col].dropna()
    s.name = ticker
    return s

def pct_to_str(x: float) -> str:
    return "—" if pd.isna(x) else f"{x:.2%}"

def annualize_return(daily_ret: pd.Series) -> float:
    if daily_ret.empty:
        return np.nan
    return (1 + daily_ret.mean())**252 - 1

def annualize_vol(daily_ret: pd.Series) -> float:
    if daily_ret.empty:
        return np.nan
    return daily_ret.std() * np.sqrt(252)

def sharpe_ratio(daily_ret: pd.Series, rf_annual: float) -> float:
    ann_ret = annualize_return(daily_ret)
    ann_vol = annualize_vol(daily_ret)
    if pd.isna(ann_vol) or ann_vol == 0:
        return np.nan
    return (ann_ret - rf_annual) / ann_vol

def max_drawdown(cum_curve: pd.Series) -> float:
    if cum_curve.empty:
        return np.nan
    roll_max = cum_curve.cummax()
    dd = cum_curve / roll_max - 1.0
    return float(dd.min())

def make_portfolio_returns(price_df: pd.DataFrame, weights: dict[str, float]) -> tuple[pd.Series, pd.Series]:
    w = pd.Series(weights, index=price_df.columns).fillna(0.0)
    if w.sum() == 0:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    w = w / w.sum()
    rets = price_df.pct_change().dropna()
    if rets.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    port_ret = (rets * w).sum(axis=1)
    cum = (1 + port_ret).cumprod()
    return port_ret, cum

def monte_carlo_terminal_values(port_daily_ret: pd.Series, n_years=5, n_sims=5000, init_value=100_000):
    if port_daily_ret.empty:
        return None
    mu = port_daily_ret.mean() * 252
    sigma = port_daily_ret.std() * np.sqrt(252)
    T = n_years
    z = np.random.normal(size=n_sims)
    terminal = init_value * np.exp((mu - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    return {
        "terminal": terminal,
        "mu": float(mu),
        "sigma": float(sigma),
        "p5": float(np.percentile(terminal, 5)),
        "p50": float(np.percentile(terminal, 50)),
        "p95": float(np.percentile(terminal, 95)),
    }

# =========================
# App UI
# =========================

st.set_page_config(
    page_title="Portfolio Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 Portfolio Analyzer (Streamlit)")
st.caption("ETH + Gold + NVDA by default — add or change any ticker supported by Yahoo Finance.")

# Sidebar — inputs
with st.sidebar:
    st.header("⚙️ Settings")

    # Date range
    colA, colB = st.columns(2)
    with colA:
        start = st.text_input("Start date (YYYY-MM-DD)", value="2018-01-01")
    with colB:
        end = st.text_input("End date (YYYY-MM-DD, blank = today)", value="")

    # Default tickers
    default_tickers = ["ETH-USD", "GLD", "NVDA"]
    tickers_csv = st.text_input(
        "Tickers (comma-separated Yahoo Finance symbols)",
        value=",".join(default_tickers)
    )
    tickers = [t.strip() for t in tickers_csv.split(",") if t.strip()]

    # Weights editor
    st.write("### Portfolio Weights")
    weight_inputs = {}
    for t in tickers:
        weight_inputs[t] = st.number_input(
            f"Weight for {t}", min_value=0.0, max_value=1.0,
            value=1.0/len(tickers) if len(tickers) > 0 else 0.0,
            step=0.01, key=f"w_{t}"
        )

    # Normalize option
    normalize = st.checkbox("Normalize weights to sum to 1 automatically", value=True)

    # Risk-free rate for Sharpe
    rf = st.number_input("Risk-free rate (annual, e.g., 0.03 for 3%)",
                         min_value=0.0, max_value=0.2, value=0.03, step=0.005)

    # Rolling corr window
    roll_window = st.slider("Rolling correlation window (days)", min_value=30, max_value=180, value=90, step=10)

    # Monte Carlo settings
    st.write("### Monte Carlo")
    n_years = st.slider("Years", 1, 10, 5)
    n_sims = st.select_slider("Simulations", options=[1000, 2000, 5000, 10000, 20000], value=5000)
    init_val = st.number_input("Initial portfolio value ($)", min_value=1000, max_value=5_000_000,
                               value=100_000, step=1000)

# Fetch prices
st.subheader("1) Price Data")
series_list = []
for t in tickers:
    s = download_price_series(t, start or None, end or None)
    if s.empty:
        st.warning(f"No price data for **{t}** — check the ticker or date range.")
    else:
        series_list.append(s)

if len(series_list) < 2:
    st.stop()

prices = pd.concat(series_list, axis=1)
prices.columns = tickers

st.dataframe(prices.tail(5), use_container_width=True)

# Normalize weights (optional)
weights_raw = {t: float(weight_inputs[t]) for t in tickers}
if normalize:
    total = sum(weights_raw.values())
    if total > 0:
        weights = {k: v / total for k, v in weights_raw.items()}
    else:
        weights = weights_raw
else:
    weights = weights_raw

# Charts: normalized prices
st.subheader("2) Charts")
with st.expander("Normalized Prices (indexed to 1.0)", expanded=True):
    fig1, ax1 = plt.subplots(figsize=(9, 4))
    (prices / prices.iloc[0]).plot(ax=ax1, lw=1.4)
    ax1.set_title("Normalized Prices")
    ax1.set_ylabel("Index (Start = 1.0)")
    ax1.grid(alpha=0.3)
    st.pyplot(fig1, clear_figure=True)

# Portfolio series
port_ret, port_cum = make_portfolio_returns(prices, weights)
if port_ret.empty:
    st.error("Portfolio returns are empty (check weights or data).")
    st.stop()

with st.expander("Portfolio Cumulative Growth", expanded=True):
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    port_cum.plot(ax=ax2, lw=1.6, color="tab:blue")
    ax2.set_title("Portfolio Cumulative Growth")
    ax2.set_ylabel("Growth (Start = 1.0)")
    ax2.grid(alpha=0.3)
    st.pyplot(fig2, clear_figure=True)

# Rolling correlation
st.subheader("3) Correlation")
c1, c2 = st.columns(2)
with c1:
    a = st.selectbox("Asset A", tickers, index=0)
with c2:
    b = st.selectbox("Asset B", tickers, index=min(1, len(tickers)-1))

rets = prices.pct_change().dropna()
corr_mat = rets.corr().round(2)

cA, cB = st.columns([1, 1])
with cA:
    st.write("**Daily Return Correlation Matrix**")
    st.dataframe(corr_mat, use_container_width=True)
with cB:
    rc = rets[a].rolling(roll_window).corr(rets[b]).dropna()
    if rc.empty:
        st.info("Rolling correlation series is empty.")
    else:
        fig3, ax3 = plt.subplots(figsize=(9, 3.6))
        rc.plot(ax=ax3, lw=1.4, color="tab:orange")
        ax3.set_title(f"Rolling Correlation ({a} vs {b}) — window={roll_window}d")
        ax3.set_ylabel("Correlation")
        ax3.grid(alpha=0.3)
        st.pyplot(fig3, clear_figure=True)

# Performance summary table
st.subheader("4) Performance Summary")
rows = []
for t in tickers:
    r = rets[t]
    rows.append([
        t,
        pct_to_str(annualize_return(r)),
        pct_to_str(annualize_vol(r)),
        f"{sharpe_ratio(r, rf):.2f}" if not pd.isna(sharpe_ratio(r, rf)) else "—",
        pct_to_str(max_drawdown((1 + r).cumprod()))
    ])

rows.append([
    "PORTFOLIO",
    pct_to_str(annualize_return(port_ret)),
    pct_to_str(annualize_vol(port_ret)),
    f"{sharpe_ratio(port_ret, rf):.2f}" if not pd.isna(sharpe_ratio(port_ret, rf)) else "—",
    pct_to_str(max_drawdown(port_cum))
])

summary_df = pd.DataFrame(rows, columns=["Asset", "Ann. Return", "Ann. Vol", "Sharpe", "Max DD"])
st.dataframe(summary_df, use_container_width=True)

# Monte Carlo
st.subheader("5) Monte Carlo Simulation")
mc = monte_carlo_terminal_values(port_ret, n_years=n_years, n_sims=n_sims, init_value=init_val)
if mc is None:
    st.info("Not enough return history for Monte Carlo.")
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Assumed μ (annualized)", f"{mc['mu']:.2%}")
    c2.metric("Assumed σ (annualized)", f"{mc['sigma']:.2%}")
    c3.metric("Simulations", f"{n_sims:,}")

    c4, c5, c6 = st.columns(3)
    c4.metric("5th percentile", f"${mc['p5']:,.0f}")
    c5.metric("Median", f"${mc['p50']:,.0f}")
    c6.metric("95th percentile", f"${mc['p95']:,.0f}")

    figH, axH = plt.subplots(figsize=(9, 3.8))
    axH.hist(mc["terminal"], bins=60)
    axH.set_title(f"Monte Carlo Terminal Value Distribution ({n_years} years, initial ${init_val:,.0f})")
    axH.set_xlabel("Terminal value ($)")
    axH.set_ylabel("Frequency")
    axH.grid(alpha=0.3)
    st.pyplot(figH, clear_figure=True)

st.success("Done! Adjust tickers, weights, dates, and settings in the sidebar.")

