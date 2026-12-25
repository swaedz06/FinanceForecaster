# FinanceForecaster — Algorithmic Market & Crypto Trend Engine (Week 1)

**Internship:** SkillMe – Data Science Engineering Internship  
**Milestone:** Week 1 – Pull Stock Data and Explore Trends

---

## Project Overview

**FinanceForecaster** is an educational financial data engineering and exploratory analysis project built in Python and Jupyter Notebook. For **Week 1**, the project collects two years of real daily historical stock market data for **Apple (`AAPL`)**, **Microsoft (`MSFT`)**, and **Tesla (`TSLA`)**, handles real-world `yfinance` formatting nuances (`MultiIndex` columns and trailing empty rows), and explores price trends, daily returns, rolling moving averages, and return volatility.

---

## Week 1 Objectives

1. Set up a clean, modular Python and Jupyter data-analysis workspace.
2. Download two years of real daily historical market data (`AAPL`, `MSFT`, `TSLA`) with `yfinance`.
3. Handle `DatetimeIndex` normalization, `MultiIndex` columns, and missing-data checks safely without generating synthetic replacement data.
4. Perform Exploratory Data Analysis (EDA):
   - Closing price comparison chart
   - Daily percentage return calculations & distribution histograms
   - 20-day and 50-day rolling moving average trend charts
   - Volatility comparison table and bar chart
5. Document data-backed findings in `notebooks/week1_stock_analysis.ipynb` and save generated charts inside `outputs/`.

---

## Technologies Used

- **Python 3.11**
- **yfinance** (`1.9.0`) — Historical stock data retrieval
- **pandas** (`3.1.2`) — Time-series indexing, `pct_change()`, `rolling().mean()`, comparison tables
- **numpy** (`2.4.6`) — Numerical computations & volatility scaling
- **matplotlib** (`3.11.2`) — Line plots, return histograms, and bar charts
- **Jupyter** (`1.1.1`) — Interactive exploratory notebook environment

---

## Project Structure

```text
FinanceForecaster/
├── data/
│   └── closing_prices_2y.csv
├── notebooks/
│   └── week1_stock_analysis.ipynb
├── outputs/
│   ├── closing_prices_comparison.png
│   ├── daily_returns_histograms.png
│   ├── rolling_moving_averages.png
│   └── volatility_comparison.png
├── src/
│   ├── __init__.py
│   └── data_loader.py
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation Instructions

1. Clone the repository and navigate to the project folder:

```powershell
git clone https://github.com/swaedz06/FinanceForecaster.git
cd FinanceForecaster
```

2. Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (.venv)"
```

---

## How to Run the Notebook

Launch Jupyter Notebook from inside the project root (`D:\Projects\FinanceForecaster`) using the `.venv` environment:

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook notebooks\week1_stock_analysis.ipynb
```

Or re-execute the entire notebook non-interactively from top to bottom:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\week1_stock_analysis.ipynb
```

---

## Analysis Performed (`2024-12-23` to `2026-12-21`, 500 Trading Days)

- **Data Inspection & Cleaning**: Verified `MultiIndex` normalization, `DatetimeIndex`, `head()`, `info()`, and removed `1` trailing empty placeholder row (`2026-12-22`), leaving `0` missing values across `500` trading days.
- **Closing Price Comparison**: Plotted all three tickers on one chart (`outputs/closing_prices_comparison.png`).
- **Daily Returns**: Calculated `pct_change()` returns and visualized return distributions (`outputs/daily_returns_histograms.png`).
- **Rolling Averages**: Plotted `20`-day and `50`-day moving averages alongside closing prices (`outputs/rolling_moving_averages.png`).
- **Volatility Comparison**: Compared daily return standard deviations (`TSLA`: `3.5835%`, `MSFT`: `1.9113%`, `AAPL`: `1.8415%`) in a sorted `pandas` table and bar chart (`outputs/volatility_comparison.png`).

---

## Generated Charts

![Daily Closing Price Comparison](outputs/closing_prices_comparison.png)

![Daily Percentage Returns Histograms](outputs/daily_returns_histograms.png)

![20-Day and 50-Day Rolling Moving Averages](outputs/rolling_moving_averages.png)

![Daily Return Volatility Comparison](outputs/volatility_comparison.png)

---

## Week 2 — Clean Data and Engineer Trading Features

**Milestone:** Week 2 – Clean Data and Engineer Trading Features  
**Notebook:** `notebooks/week2_feature_engineering.ipynb`

### Data Cleaning Decisions

- Loaded the existing Week 1 real historical closing-price dataset (`data/closing_prices_2y.csv`) covering **500 trading days** from `2024-12-23` to `2026-12-21` for `AAPL`, `MSFT`, and `TSLA`.
- Verified **0 missing values**, **0 zero/negative prices**, and **0 duplicate dates** across all three tickers, with a chronologically sorted `DatetimeIndex`.
- Inspected calendar-day gaps and all **21 absent weekdays** between `2024-12-23` and `2026-12-21`:
  - `1`-day gaps (`387`): consecutive trading days.
  - `2`-day gaps (`8`): mid-week U.S. market holiday closures.
  - `3`-day gaps (`91`): regular weekends (Friday to Monday).
  - `4`-day gaps (`13`): three-day holiday weekends.
  - Every absent weekday matches an official NYSE/NASDAQ closure (**0 unexplained weekday gaps**), including the `2025-01-09` National Day of Mourning closure.
- **No artificial dates were inserted and no weekends/holidays were forward-filled**, preserving real trading observations and accurate daily returns.

### Feature Engineering (`add_features(df)`)

Implemented a reusable `add_features(df)` function in `notebooks/week2_feature_engineering.ipynb` that returns a copy of a single-ticker DataFrame with five new columns:

| Column | Formula | Expected Leading `NaN`s | Description |
| --- | --- | :---: | --- |
| `return_1d` | `Close.pct_change()` | `1` | Daily simple percentage return |
| `ma_20` | `Close.rolling(window=20).mean()` | `19` | 20-trading-day simple moving average |
| `ma_50` | `Close.rolling(window=50).mean()` | `49` | 50-trading-day simple moving average |
| `lag_1` | `Close.shift(1)` | `1` | Previous trading day's closing price |
| `signal` | MA crossover via `shift(1)` | `0` | Moving-average crossover signal (`1`, `-1`, `0`) |

All `NaN` values occur strictly in the leading warm-up rows; **0 unexpected `NaN` values** remain after validation.

### Moving-Average Crossover Logic

Using previous-day moving averages `prev_ma20 = ma_20.shift(1)` and `prev_ma50 = ma_50.shift(1)` with `notna()` guards:

- **Bullish (`+1`):** `(prev_ma20 <= prev_ma50) & (ma_20 > ma_50)`
- **Bearish (`-1`):** `(prev_ma20 >= prev_ma50) & (ma_20 < ma_50)`
- **Neutral (`0`):** All other days (including warm-up rows where either moving average is `NaN`).

### Signal Counts (`2024-12-23` to `2026-12-21`, 500 Trading Days)

| Ticker | Bullish (`+1`) | Bearish (`-1`) | Neutral (`0`) | Total Crossovers |
| --- | :---: | :---: | :---: | :---: |
| `AAPL` | `6` | `7` | `487` | `13` |
| `MSFT` | `4` | `4` | `492` | `8` |
| `TSLA` | `6` | `5` | `489` | `11` |

### Generated Week 2 Files

- **Notebook:** `notebooks/week2_feature_engineering.ipynb`
- **Engineered CSV datasets** (reloaded and verified to match in-memory DataFrames, `DatetimeIndex`, columns, and signal counts):
  - `data/AAPL_features.csv`
  - `data/MSFT_features.csv`
  - `data/TSLA_features.csv`
- **Crossover signal charts:**
  - `outputs/AAPL_crossover_signals.png`
  - `outputs/MSFT_crossover_signals.png`
  - `outputs/TSLA_crossover_signals.png`

![AAPL Closing Price, MA20, MA50 and Crossover Signals](outputs/AAPL_crossover_signals.png)

![MSFT Closing Price, MA20, MA50 and Crossover Signals](outputs/MSFT_crossover_signals.png)

![TSLA Closing Price, MA20, MA50 and Crossover Signals](outputs/TSLA_crossover_signals.png)

### How to Run the Week 2 Notebook

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook notebooks\week2_feature_engineering.ipynb
```

Or execute it end-to-end from the command line:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\week2_feature_engineering.ipynb
```

---

## Week 3 — Forecast Prices with Linear Regression

**Milestone:** Week 3 – Forecast Prices with Linear Regression  
**Notebook:** `notebooks/week3_linear_regression.ipynb`

### Forecasting Approach

- Loaded the engineered Week 2 feature CSVs (`data/AAPL_features.csv`, `data/MSFT_features.csv`, `data/TSLA_features.csv`) with `Date` parsed as a sorted `DatetimeIndex`.
- Created the next-trading-day target `next_close = Close.shift(-1)` and dropped `50` unusable rows per ticker (`49` leading warm-up rows from `ma_50` + `1` final row `2026-12-21` with no future target), leaving **450 usable trading days** (`2025-03-07` to `2026-12-18`).
- Used **exactly four features** (excluding current `Close` and future `next_close` from the model):
  - `ma_20`, `ma_50`, `return_1d`, `lag_1`
- Target: **`next_close`**
- Trained one `sklearn.linear_model.LinearRegression` model per ticker strictly on the training split and evaluated against the **naive baseline** (`baseline_prediction = Close`).

### Chronological 80/20 Train/Test Split (No Shuffling)

| Ticker | Train Rows | Train Date Range | Test Rows | Test Date Range |
| --- | :---: | --- | :---: | --- |
| `AAPL` | `360` | `2025-03-07` to `2026-08-12` | `90` | `2026-08-13` to `2026-12-18` |
| `MSFT` | `360` | `2025-03-07` to `2026-08-12` | `90` | `2026-08-13` to `2026-12-18` |
| `TSLA` | `360` | `2025-03-07` to `2026-08-12` | `90` | `2026-08-13` to `2026-12-18` |

Random splitting is inappropriate for time-series forecasting because shuffling leaks future observations into the training set and produces overly optimistic scores.

### Actual Results: Linear Regression vs. Naive Baseline

| Ticker | LR MAE | Baseline MAE | MAE Diff (LR − Base) | LR RMSE | Baseline RMSE | RMSE Diff (LR − Base) | Beats Baseline? |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AAPL` | `$3.6722` | `$3.5928` | `+$0.0795` (`+2.21%`) | `$4.7002` | `$4.6231` | `+$0.0770` (`+1.67%`) | No |
| `MSFT` | `$7.1542` | `$7.3056` | `-$0.1514` (`-2.07%`) | `$9.2564` | `$9.3729` | `-$0.1165` (`-1.24%`) | Yes (slightly) |
| `TSLA` | `$8.9377` | `$8.8227` | `+$0.1151` (`+1.30%`) | `$12.4529` | `$12.3916` | `+$0.0614` (`+0.50%`) | No |

Across the 90-day test period, Linear Regression **does not consistently beat** the naive "tomorrow equals today" baseline: it performs slightly worse on `AAPL` and `TSLA` and only marginally better on `MSFT`, with every difference between `0.5%` and `2.2%`.

### Generated Week 3 Files

- **Notebook:** `notebooks/week3_linear_regression.ipynb`
- **Prediction CSVs** (`90` test rows each; columns: `Date,next_close,lr_prediction,baseline_prediction`):
  - `data/AAPL_predictions.csv`
  - `data/MSFT_predictions.csv`
  - `data/TSLA_predictions.csv`
- **Forecast charts:**
  - `outputs/AAPL_linear_regression_forecast.png`
  - `outputs/MSFT_linear_regression_forecast.png`
  - `outputs/TSLA_linear_regression_forecast.png`

![AAPL Actual vs Predicted Next-Day Close](outputs/AAPL_linear_regression_forecast.png)

![MSFT Actual vs Predicted Next-Day Close](outputs/MSFT_linear_regression_forecast.png)

![TSLA Actual vs Predicted Next-Day Close](outputs/TSLA_linear_regression_forecast.png)

### How to Run the Week 3 Notebook

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook notebooks\week3_linear_regression.ipynb
```

Or execute it end-to-end from the command line:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks\week3_linear_regression.ipynb
```

---

## Week 4 — Interactive Streamlit Dashboard

**Milestone:** Week 4 – Build and Ship the FinanceForecaster Streamlit Dashboard  
**App entry point:** `app.py`

### Overview

FinanceForecaster's Week 4 deliverable wraps the project's real stock data pipeline, Week 2 feature engineering, and Week 3 Linear Regression forecasting workflow into an interactive **Streamlit** web dashboard (`app.py`).

### Dashboard Features

- **Ticker Selector (`AAPL`, `MSFT`, `TSLA`):** Switching tickers dynamically updates all KPIs, moving averages, crossover markers, forecast cards, Week 3 test metrics, and data tables.
- **Cached Live Market Data:** Downloads ~2 years of daily adjusted closing prices via `yfinance` using `@st.cache_data(ttl=3600)` (1-hour cache) with a **Refresh Live Data** button and graceful error handling (never substitutes synthetic data).
- **Date Range Filter & Display Toggles:** Sidebar date-range picker scoped safely to each ticker's available history, plus toggles for `MA20`, `MA50`, and crossover signal markers.
- **Summary Metrics (`st.metric`):** Latest closing price (with 1-day return), bullish crossover count (`+1`), bearish crossover count (`-1`), and latest crossover signal (`Bullish`, `Bearish`, or `None`).
- **Next-Day Forecast Section:** Loads the saved `.joblib` deployment model for the selected ticker, predicts the next closing price from the latest valid trading row, compares it against the naive baseline (latest close), and displays expandable model metadata.
- **Week 3 Held-Out Test Metrics:** Dynamically loads `data/{TICKER}_predictions.csv` to display exact Week 3 out-of-sample MAE and RMSE alongside the baseline, clearly separated from the live forecast.
- **Graceful Edge-Case Handling:** Clean warnings/errors if `yfinance` fails, returned data is empty, a saved `.joblib` model is missing/corrupt, or fewer than 50 trading days exist.
- **Prominent Disclaimer:** Clearly displays *"Not financial advice. For educational purposes only."*

### Deployment Models (`models/`)

Since Week 3 did not persist model files, `src/train_models.py` trains and saves one reusable `LinearRegression` deployment artifact per ticker:

- `models/AAPL_linear_regression.joblib` (`450` valid rows, `2025-03-07` to `2026-12-18`)
- `models/MSFT_linear_regression.joblib` (`450` valid rows, `2025-03-07` to `2026-12-18`)
- `models/TSLA_linear_regression.joblib` (`450` valid rows, `2025-03-07` to `2026-12-18`)
- `models/model_metadata.json` (human-readable summary of feature order, target, training window, intercept, and coefficients)

> **Important distinction:** These deployment models are **refitted on all available valid historical rows** from Week 2's feature CSVs (`data/*_features.csv`) using the exact same four features (`ma_20`, `ma_50`, `return_1d`, `lag_1`) and `next_close` target. Week 3's held-out chronological 80/20 test metrics (`data/*_predictions.csv`) remain completely separate and unchanged.

### Technologies Used (Complete Project)

- **Python 3.11**
- **Streamlit** — Interactive dashboard UI and caching (`@st.cache_data(ttl=3600)`)
- **yfinance** — Real daily historical stock data retrieval
- **pandas & numpy** — Time-series cleaning, rolling windows, crossover signals
- **scikit-learn** — `LinearRegression`, `MAE`, and `RMSE`
- **joblib** — Reusable model artifact persistence
- **matplotlib** — Price, moving average, crossover, and forecast charts
- **Jupyter** — Exploratory and evaluation notebooks (Weeks 1–3)

### Forecasting Methodology & Model vs. Naive Baseline

- Uses **four causal features**: `ma_20`, `ma_50`, `return_1d`, and `lag_1` (excluding `Close` and future prices from `X`).
- Predicts **`next_close`** (next trading day's adjusted closing price).
- Compares against the **naive baseline** (`tomorrow = today's Close`).
- On Week 3's held-out 90-day test set (`2026-08-13` to `2026-12-18`), Linear Regression did **not** consistently beat the naive baseline: it was slightly worse on `AAPL` (`+$0.0795` MAE / `+$0.0770` RMSE) and `TSLA` (`+$0.1151` MAE / `+$0.0614` RMSE), and only marginally better on `MSFT` (`-$0.1514` MAE / `-$0.1165` RMSE).

### Known Limitations

- Daily equity prices closely resemble a short-term random walk, so simple linear trend/lag models track the naive baseline tightly and cannot reliably anticipate news, earnings surprises, or macro shocks.
- `lag_1` and `return_1d` together approximate today's `Close`, limiting how much independent signal Linear Regression extracts beyond the baseline.
- Only price-derived features are included (no volume, fundamentals, options data, or sentiment).
- `yfinance` relies on public Yahoo Finance endpoints and may occasionally experience rate limits or network delays.
- Deployment `.joblib` models are trained on historical data through `2026-12-18` and are **not** automatically retrained when the dashboard fetches newer prices.

### Dashboard Screenshots

![FinanceForecaster Dashboard Overview (AAPL)](screenshots/dashboard_overview.png)

![Next-Day Forecast and Week 3 Held-Out Metrics (AAPL)](screenshots/forecast_section.png)

![Ticker Comparison View (MSFT)](screenshots/ticker_comparison.png)

![Recent Engineered Data Tab Showing Readable Signal Labels (TSLA)](screenshots/engineered_data.png)

![Crossover Signal History Tab (TSLA)](screenshots/crossover_history.png)

### Demo Video

[Watch the 57-second silent demo](demo/financeforecaster_demo.mp4)

### Installation & Running the Dashboard

1. Activate your virtual environment and install all dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. (Optional) Regenerate the reusable deployment models:

```powershell
python -m src.train_models
```

3. Launch the Streamlit dashboard:

```powershell
streamlit run app.py
```

(Or directly via the virtual environment interpreter without activating:)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Financial Disclaimer

> **Not financial advice. For educational purposes only.** All charts, crossover indicators, and model predictions are generated for learning and demonstration purposes and must not be used as investment advice or trading recommendations.

---

## Disclaimer

> **This project is for educational purposes only and does not constitute financial advice.**
