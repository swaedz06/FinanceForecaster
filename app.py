"""FinanceForecaster — Interactive Streamlit Dashboard (Week 4).

Educational stock trend & next-day Linear Regression forecasting dashboard
for AAPL, MSFT, and TSLA. Not financial advice.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.data_loader import extract_closing_prices
from src.features import FEATURE_COLUMNS, SUPPORTED_TICKERS, add_features

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

TICKER_LABELS = {
    "AAPL": "AAPL — Apple Inc.",
    "MSFT": "MSFT — Microsoft Corp.",
    "TSLA": "TSLA — Tesla, Inc.",
}

# ---------------------------------------------------------------------------
# Page configuration & clean styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="FinanceForecaster",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .disclaimer-banner {
        background-color: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.55);
        border-left: 5px solid #d97706;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 1rem;
        font-weight: 500;
      }
      .subtitle-text {
        color: #64748b;
        font-size: 1.02rem;
        margin-top: -0.6rem;
        margin-bottom: 1rem;
      }
      .section-note {
        font-size: 0.9rem;
        color: #64748b;
        margin-top: -0.35rem;
        margin-bottom: 0.75rem;
      }
      .signal-badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
      }
      div[data-testid="stMetric"] {
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        background-color: rgba(148, 163, 184, 0.05);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data & artifact loaders
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner="Downloading ~2 years of market data...")
def load_stock_history(ticker: str) -> pd.DataFrame:
    """Download ~2 years of daily closing prices for a single ticker via yfinance."""
    try:
        raw_data = yf.download(
            tickers=ticker,
            period="2y",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Could not download data for {ticker} from yfinance: {exc}") from exc

    if raw_data is None or raw_data.empty:
        raise RuntimeError(
            f"No market data was returned for {ticker}. Check your internet connection and try again."
        )

    close_df = extract_closing_prices(raw_data, [ticker])
    if close_df.empty or close_df[ticker].dropna().empty:
        raise RuntimeError(f"Closing price data for {ticker} is empty or completely missing.")

    single_df = close_df[[ticker]].rename(columns={ticker: "Close"})
    single_df = single_df.dropna(subset=["Close"]).sort_index()
    return single_df


@st.cache_resource(show_spinner=False)
def load_model_artifact(ticker: str) -> dict | None:
    """Load the saved deployment LinearRegression model and metadata for a ticker."""
    artifact_path = MODELS_DIR / f"{ticker}_linear_regression.joblib"
    if not artifact_path.exists():
        return None
    try:
        payload = joblib.load(artifact_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model artifact '{artifact_path.name}': {exc}") from exc

    if not isinstance(payload, dict) or "model" not in payload or "metadata" not in payload:
        raise RuntimeError(f"Model artifact '{artifact_path.name}' has an unexpected format.")
    return payload


@st.cache_data(show_spinner=False)
def load_week3_metrics(ticker: str) -> dict | None:
    """Compute held-out Week 3 MAE & RMSE directly from data/{ticker}_predictions.csv."""
    pred_csv = DATA_DIR / f"{ticker}_predictions.csv"
    if not pred_csv.exists():
        return None

    pred_df = pd.read_csv(pred_csv, parse_dates=["Date"], index_col="Date").sort_index()
    required = ["next_close", "lr_prediction", "baseline_prediction"]
    if not all(col in pred_df.columns for col in required) or pred_df.empty:
        return None

    y_true = pred_df["next_close"]
    lr_mae = float(mean_absolute_error(y_true, pred_df["lr_prediction"]))
    lr_rmse = float(root_mean_squared_error(y_true, pred_df["lr_prediction"]))
    base_mae = float(mean_absolute_error(y_true, pred_df["baseline_prediction"]))
    base_rmse = float(root_mean_squared_error(y_true, pred_df["baseline_prediction"]))

    return {
        "lr_mae": lr_mae,
        "lr_rmse": lr_rmse,
        "baseline_mae": base_mae,
        "baseline_rmse": base_rmse,
        "mae_diff": lr_mae - base_mae,
        "rmse_diff": lr_rmse - base_rmse,
        "test_rows": int(len(pred_df)),
        "test_start": str(pred_df.index.min().date()),
        "test_end": str(pred_df.index.max().date()),
        "beats_baseline_mae": lr_mae < base_mae,
        "beats_baseline_rmse": lr_rmse < base_rmse,
    }


def get_latest_crossover(df: pd.DataFrame) -> tuple[str, str]:
    """Return ('Bullish' | 'Bearish' | 'None', date_label) from engineered features."""
    events = df[df["signal"] != 0]
    if events.empty:
        return "None", "No crossover in range"
    last_date = events.index[-1]
    last_signal = int(events["signal"].iloc[-1])
    label = "Bullish" if last_signal == 1 else "Bearish"
    return label, f"{last_date.date()}"


def build_price_chart(
    ticker: str,
    filtered_df: pd.DataFrame,
    show_ma20: bool,
    show_ma50: bool,
    show_signals: bool,
) -> plt.Figure:
    """Create a dark-themed closing price chart with MA20, MA50, and crossover markers."""
    plt.rcParams["text.parse_math"] = False
    fig, ax = plt.subplots(figsize=(12, 5.2))

    # Match Streamlit dark dashboard palette for crisp readability
    bg_fig = "#0e1117"
    bg_ax = "#131720"
    fig.patch.set_facecolor(bg_fig)
    ax.set_facecolor(bg_ax)

    ax.plot(
        filtered_df.index,
        filtered_df["Close"],
        label=f"{ticker} Close",
        color="#e2e8f0",
        linewidth=1.6,
        alpha=0.95,
    )

    if show_ma20 and filtered_df["ma_20"].notna().any():
        ax.plot(
            filtered_df.index,
            filtered_df["ma_20"],
            label="MA20 (20-Day)",
            color="#38bdf8",
            linewidth=1.7,
        )

    if show_ma50 and filtered_df["ma_50"].notna().any():
        ax.plot(
            filtered_df.index,
            filtered_df["ma_50"],
            label="MA50 (50-Day)",
            color="#fbbf24",
            linewidth=1.7,
        )

    if show_signals:
        bull_df = filtered_df[filtered_df["signal"] == 1]
        bear_df = filtered_df[filtered_df["signal"] == -1]
        if not bull_df.empty:
            ax.scatter(
                bull_df.index,
                bull_df["ma_20"],
                marker="^",
                color="#22c55e",
                edgecolors=bg_fig,
                linewidths=0.9,
                s=130,
                zorder=5,
                label=f"Bullish Crossover (+1): {len(bull_df)}",
            )
        if not bear_df.empty:
            ax.scatter(
                bear_df.index,
                bear_df["ma_20"],
                marker="v",
                color="#f87171",
                edgecolors=bg_fig,
                linewidths=0.9,
                s=130,
                zorder=5,
                label=f"Bearish Crossover (-1): {len(bear_df)}",
            )

    ax.set_title(
        f"{ticker} — Closing Price & Moving Averages "
        f"({filtered_df.index.min().date()} to {filtered_df.index.max().date()})",
        fontsize=13,
        fontweight="bold",
        color="#f8fafc",
        pad=12,
    )
    ax.set_xlabel("Date", fontsize=10, color="#cbd5e1")
    ax.set_ylabel("Price (USD, Adjusted Close)", fontsize=10, color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1", labelsize=9.5)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    ax.grid(True, linestyle="-", alpha=0.45, color="#334155")
    legend = ax.legend(
        loc="best",
        frameon=True,
        facecolor="#1e293b",
        edgecolor="#475569",
        labelcolor="#f1f5f9",
        fontsize=9.5,
    )
    legend.get_frame().set_alpha(0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    fig.tight_layout()
    return fig


def render_forecast_section(ticker: str, feat_df: pd.DataFrame) -> None:
    """Render the Linear Regression next-day forecast and Week 3 held-out metrics."""
    st.subheader(f"Next-Day Price Forecast — {ticker}")
    st.markdown(
        '<p class="section-note">'
        "Uses a saved LinearRegression deployment model trained on all valid historical rows "
        "in Week 2's dataset. Historical Week 3 test-set metrics are shown separately below."
        "</p>",
        unsafe_allow_html=True,
    )

    # Load saved model artifact gracefully
    try:
        artifact = load_model_artifact(ticker)
    except RuntimeError as exc:
        st.error(f"Model loading error: {exc}")
        artifact = None

    # Find latest row with valid (non-NaN) values for all required features
    valid_rows = feat_df.dropna(subset=FEATURE_COLUMNS + ["Close"])
    if artifact is None:
        st.warning(
            f"Saved model artifact `models/{ticker}_linear_regression.joblib` was not found. "
            "Run `python -m src.train_models` to generate reusable model files."
        )
    elif valid_rows.empty:
        st.warning(
            f"Insufficient historical data for {ticker} to compute all four model features "
            f"({', '.join(FEATURE_COLUMNS)}). At least 50 trading days are required."
        )
    else:
        model = artifact["model"]
        metadata = artifact["metadata"]
        model_features = metadata.get("features", FEATURE_COLUMNS)

        latest_row = valid_rows.iloc[[-1]]
        latest_date = latest_row.index[0].date()
        latest_close = float(latest_row["Close"].iloc[0])

        # Compute next-day forecast using the exact saved feature order
        try:
            X_latest = latest_row[model_features]
            predicted_next_close = float(model.predict(X_latest)[0])
        except Exception as exc:
            st.error(f"Could not generate prediction for {ticker}: {exc}")
            predicted_next_close = None

        if predicted_next_close is not None:
            diff_dollars = predicted_next_close - latest_close
            diff_pct = (diff_dollars / latest_close * 100) if latest_close != 0 else 0.0

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    label="Predicted Next-Day Close (LR)",
                    value=f"${predicted_next_close:,.2f}",
                    delta=f"{diff_dollars:+.2f} ({diff_pct:+.2f}%) vs latest",
                )
            with col2:
                st.metric(
                    label="Naive Baseline (Latest Close)",
                    value=f"${latest_close:,.2f}",
                    delta=f"As of {latest_date}",
                    delta_color="off",
                )
            with col3:
                diff_sign = "+" if diff_dollars >= 0 else "-"
                st.metric(
                    label="Model − Baseline Difference",
                    value=f"{diff_sign}${abs(diff_dollars):,.2f}",
                    delta=f"{diff_pct:+.2f}%",
                    delta_color="off",
                )

            st.caption(
                f"Forecast generated from the latest valid trading day (**{latest_date}**). "
                "This estimate is **not** a guaranteed future price and should not be used for "
                "real-world trading decisions."
            )

        with st.expander("Deployment Model Details & Metadata"):
            st.write(
                f"**Artifact:** `{metadata.get('artifact_file', f'models/{ticker}_linear_regression.joblib')}`  \n"
                f"**Model Type:** `{metadata.get('model_type', 'LinearRegression')}`  \n"
                f"**Training Period (Deployment Refit):** `{metadata.get('train_start')}` to "
                f"`{metadata.get('train_end')}` (`{metadata.get('train_rows')}` valid rows)  \n"
                f"**Feature Order:** `{', '.join(model_features)}`  \n"
                f"**Target:** `{metadata.get('target', 'next_close')}`  \n"
                f"**Note:** {metadata.get('note', '')}"
            )
            coefs = metadata.get("coefficients", {})
            if coefs:
                coef_table = pd.DataFrame(
                    [{"Parameter": "intercept", "Value": metadata.get("intercept", 0.0)}]
                    + [{"Parameter": k, "Value": v} for k, v in coefs.items()]
                )
                st.dataframe(coef_table, hide_index=True, width="stretch")

    # Separate block: Week 3 held-out test metrics (distinct from new forecast!)
    st.markdown("#### Week 3 Held-Out Test-Set Metrics (Historical Evaluation)")
    st.markdown(
        '<p class="section-note">'
        "Computed directly from Week 3's out-of-sample chronological 80/20 test predictions "
        "(<code>data/*_predictions.csv</code>). These historical metrics are separate from the live "
        "deployment model refit above."
        "</p>",
        unsafe_allow_html=True,
    )

    w3 = load_week3_metrics(ticker)
    if w3 is None:
        st.info(f"Week 3 prediction CSV `data/{ticker}_predictions.csv` is not available.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric(
                label="Week 3 LR MAE",
                value=f"${w3['lr_mae']:.4f}",
                delta=f"{w3['mae_diff']:+.4f} vs baseline",
                delta_color="inverse",
            )
        with m2:
            st.metric(
                label="Week 3 Baseline MAE",
                value=f"${w3['baseline_mae']:.4f}",
                delta="Tomorrow = Today",
                delta_color="off",
            )
        with m3:
            st.metric(
                label="Week 3 LR RMSE",
                value=f"${w3['lr_rmse']:.4f}",
                delta=f"{w3['rmse_diff']:+.4f} vs baseline",
                delta_color="inverse",
            )
        with m4:
            st.metric(
                label="Week 3 Baseline RMSE",
                value=f"${w3['baseline_rmse']:.4f}",
                delta="Tomorrow = Today",
                delta_color="off",
            )

        if w3["beats_baseline_mae"] and w3["beats_baseline_rmse"]:
            verdict = (
                f"On Week 3's held-out test set ({w3['test_start']} to {w3['test_end']}, "
                f"{w3['test_rows']} trading days), Linear Regression slightly outperformed the "
                f"naive baseline by ${abs(w3['mae_diff']):.4f} MAE and ${abs(w3['rmse_diff']):.4f} RMSE."
            )
        else:
            verdict = (
                f"On Week 3's held-out test set ({w3['test_start']} to {w3['test_end']}, "
                f"{w3['test_rows']} trading days), Linear Regression did **not** beat the naive "
                f"baseline (MAE {w3['mae_diff']:+.4f}, RMSE {w3['rmse_diff']:+.4f})."
            )
        st.info(verdict + " Daily stock prices remain noisy and hard to predict.")


def main() -> None:
    # Header & prominent disclaimer
    st.title("📈 FinanceForecaster")
    st.markdown(
        '<p class="subtitle-text">'
        "Explore two years of real daily stock prices, moving-average crossover signals, "
        "and next-day Linear Regression vs. naive baseline estimates for AAPL, MSFT, and TSLA."
        "</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="disclaimer-banner">'
        "⚠️ <strong>Disclaimer:</strong> Not financial advice. For educational purposes only."
        "</div>",
        unsafe_allow_html=True,
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Controls")
        ticker = st.selectbox(
            "Select Ticker",
            options=SUPPORTED_TICKERS,
            format_func=lambda t: TICKER_LABELS.get(t, t),
            index=0,
        )
        st.divider()
        st.subheader("Chart Display")
        show_ma20 = st.checkbox("Show MA20 (20-day)", value=True)
        show_ma50 = st.checkbox("Show MA50 (50-day)", value=True)
        show_signals = st.checkbox("Show crossover markers", value=True)
        st.divider()
        st.caption(
            "Market data is downloaded from Yahoo Finance via `yfinance` and cached for "
            "1 hour (`st.cache_data(ttl=3600)`)."
        )
        if st.button("Refresh Live Data", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    # Load live ~2-year stock history
    try:
        price_df = load_stock_history(ticker)
    except RuntimeError as exc:
        st.error(f"Data download failed: {exc}")
        st.info(
            "Please check your internet connection or try clicking **Refresh Live Data** "
            "in the sidebar. No synthetic data is substituted."
        )
        return

    # Engineer exact Week 2 / Week 3 features
    feat_df = add_features(price_df)
    if feat_df.empty:
        st.error(f"No valid observations available after feature calculation for {ticker}.")
        return

    # Date range picker scoped safely to the selected ticker's available bounds
    min_date: date = feat_df.index.min().date()
    max_date: date = feat_df.index.max().date()

    with st.sidebar:
        st.divider()
        st.subheader("Date Range Filter")
        selected_range = st.date_input(
            "Filter price chart dates",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key=f"date_range_{ticker}",
        )

    if isinstance(selected_range, tuple) and len(selected_range) == 2:
        start_date, end_date = selected_range
    elif isinstance(selected_range, tuple) and len(selected_range) == 1:
        start_date = end_date = selected_range[0]
    else:
        start_date = end_date = selected_range

    if start_date > end_date:
        start_date, end_date = end_date, start_date

    filtered_df = feat_df.loc[str(start_date) : str(end_date)]
    if filtered_df.empty:
        st.warning("No trading days fall in the selected date range. Showing the full 2-year history.")
        filtered_df = feat_df

    # Summary KPI row (clearly distinguishing full 2y history vs. filtered date range)
    latest_close = float(feat_df["Close"].iloc[-1])
    latest_ret = feat_df["return_1d"].iloc[-1]
    ret_delta = f"{latest_ret * 100:+.2f}% (1d)" if pd.notna(latest_ret) else "N/A"

    is_filtered = len(filtered_df) < len(feat_df)
    full_bull_count = int((feat_df["signal"] == 1).sum())
    full_bear_count = int((feat_df["signal"] == -1).sum())
    bull_count = int((filtered_df["signal"] == 1).sum())
    bear_count = int((filtered_df["signal"] == -1).sum())
    latest_sig_label, latest_sig_date = get_latest_crossover(filtered_df)

    range_bull_caption = (
        f"Selected range (full 2y: {full_bull_count})" if is_filtered else "Full 2y history"
    )
    range_bear_caption = (
        f"Selected range (full 2y: {full_bear_count})" if is_filtered else "Full 2y history"
    )
    sig_caption = (
        f"{latest_sig_date} · selected range" if is_filtered else f"{latest_sig_date} · full 2y"
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            label=f"{ticker} Latest Close",
            value=f"${latest_close:,.2f}",
            delta=ret_delta,
        )
    with k2:
        st.metric(
            label="Bullish Crossovers (+1)",
            value=bull_count,
            delta=range_bull_caption,
            delta_color="off",
        )
    with k3:
        st.metric(
            label="Bearish Crossovers (-1)",
            value=bear_count,
            delta=range_bear_caption,
            delta_color="off",
        )
    with k4:
        st.metric(
            label="Latest Crossover Signal",
            value=latest_sig_label,
            delta=sig_caption,
            delta_color="off",
        )

    # Price & Moving Averages chart
    st.subheader(f"Price History & Moving Averages — {TICKER_LABELS.get(ticker, ticker)}")
    st.caption(
        f"Showing **{len(filtered_df)}** trading days from **{filtered_df.index.min().date()}** "
        f"to **{filtered_df.index.max().date()}** (full downloaded history: {len(feat_df)} trading days)."
    )
    fig = build_price_chart(ticker, filtered_df, show_ma20, show_ma50, show_signals)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.divider()

    # Forecast section + separate Week 3 held-out metrics
    render_forecast_section(ticker, feat_df)

    st.divider()

    # Data explorer tabs
    tab_recent, tab_signals = st.tabs(["Recent Engineered Data", "Crossover Signal History"])
    with tab_recent:
        st.caption(f"Most recent 15 trading days for {ticker} (features computed dynamically).")
        recent = filtered_df[["Close", "return_1d", "ma_20", "ma_50", "lag_1", "signal"]].tail(15).copy()
        recent["signal"] = recent["signal"].map({1: "Bullish", -1: "Bearish", 0: "Neutral"})
        recent.index = recent.index.strftime("%Y-%m-%d")
        recent = recent.sort_index(ascending=False)
        st.dataframe(
            recent.style.format(
                {
                    "Close": "${:,.2f}",
                    "return_1d": "{:+.2%}",
                    "ma_20": "${:,.2f}",
                    "ma_50": "${:,.2f}",
                    "lag_1": "${:,.2f}",
                },
                na_rep="—",
            ),
            width="stretch",
        )
    with tab_signals:
        events = filtered_df[filtered_df["signal"] != 0][["Close", "ma_20", "ma_50", "signal"]].copy()
        if events.empty:
            st.info("No moving-average crossovers occurred in the selected date range.")
        else:
            events["Type"] = events["signal"].map({1: "Bullish (+1)", -1: "Bearish (-1)"})
            events.index = events.index.strftime("%Y-%m-%d")
            events = events.sort_index(ascending=False)
            st.dataframe(
                events[["Type", "Close", "ma_20", "ma_50"]].style.format(
                    {"Close": "${:,.2f}", "ma_20": "${:,.2f}", "ma_50": "${:,.2f}"}
                ),
                width="stretch",
            )

    st.divider()
    st.caption(
        "FinanceForecaster · SkillMe Data Science Engineering Internship (Weeks 1–4) · "
        "**Not financial advice. For educational purposes only.**"
    )


if __name__ == "__main__":
    main()
