"""Train and save deployment LinearRegression models for FinanceForecaster.

Important:
- Uses the exact same four features and next_close target as Week 3.
- Fits each deployment model on ALL available historical rows with valid
  features and targets from data/{TICKER}_features.csv.
- Does NOT overwrite or alter Week 3's held-out 80/20 test metrics or CSVs.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.features import FEATURE_COLUMNS, SUPPORTED_TICKERS, TARGET_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"


def train_and_save_models() -> list[dict]:
    """Train one LinearRegression deployment model per ticker and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metadata_records: list[dict] = []

    for ticker in SUPPORTED_TICKERS:
        source_csv = DATA_DIR / f"{ticker}_features.csv"
        if not source_csv.exists():
            raise FileNotFoundError(f"Required feature dataset not found: {source_csv}")

        df = pd.read_csv(source_csv, parse_dates=["Date"], index_col="Date")
        df = df.sort_index()
        df[TARGET_COLUMN] = df["Close"].shift(-1)

        # Exclude rows with missing features or next_close target
        train_df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).copy()
        if train_df.empty:
            raise ValueError(f"No valid training rows available for {ticker}.")

        # Explicit guardrail: never allow Close or target inside FEATURES
        assert "Close" not in FEATURE_COLUMNS and TARGET_COLUMN not in FEATURE_COLUMNS

        X = train_df[FEATURE_COLUMNS]
        y = train_df[TARGET_COLUMN]

        model = LinearRegression()
        model.fit(X, y)

        artifact_path = MODELS_DIR / f"{ticker}_linear_regression.joblib"
        metadata = {
            "ticker": ticker,
            "model_type": "LinearRegression",
            "purpose": "deployment_refit_all_valid_historical_rows",
            "features": list(FEATURE_COLUMNS),
            "target": TARGET_COLUMN,
            "train_rows": int(len(train_df)),
            "train_start": str(train_df.index.min().date()),
            "train_end": str(train_df.index.max().date()),
            "source_csv": f"data/{ticker}_features.csv",
            "artifact_file": f"models/{artifact_path.name}",
            "intercept": float(model.intercept_),
            "coefficients": {
                feat: float(coef) for feat, coef in zip(FEATURE_COLUMNS, model.coef_)
            },
            "note": (
                "Refitted on all available historical rows with valid features and target. "
                "Week 3 held-out 80/20 test metrics remain separate in data/*_predictions.csv."
            ),
        }

        payload = {
            "model": model,
            "metadata": metadata,
        }
        joblib.dump(payload, artifact_path)
        metadata_records.append(metadata)

        print(
            f"Saved {artifact_path.name}: {metadata['train_rows']} rows "
            f"({metadata['train_start']} to {metadata['train_end']})"
        )

    metadata_path = MODELS_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata_records, indent=2), encoding="utf-8")
    print(f"Saved metadata summary: {metadata_path}")
    return metadata_records


if __name__ == "__main__":
    train_and_save_models()
