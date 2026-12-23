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

## Disclaimer

> **This project is for educational purposes only and does not constitute financial advice.**
