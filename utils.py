"""
utils.py
--------
Shared constants, column helpers, and small utility functions
used by both train.py and predict.py.
"""

import os
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Reproducibility ───────────────────────────────────────────
SEED = 42

# ── Paths ─────────────────────────────────────────────────────
ROOT         = Path(__file__).parent
ARTIFACTS    = ROOT / "artifacts"
MODEL_PATH   = ROOT / "model.pkl"
IMPUTER_PATH = ARTIFACTS / "imputer.pkl"
SCALER_PATH  = ARTIFACTS / "scaler.pkl"
FEATURES_PATH = ARTIFACTS / "selected_features.pkl"
FEAT_ORDER_PATH = ARTIFACTS / "feature_order.pkl"
METADATA_PATH = ARTIFACTS / "metadata.json"

# ── Dataset column definitions ────────────────────────────────
TARGET = "life_expectancy"

# Columns that are excluded from the feature matrix
EXCLUDE_COLS = ["country", TARGET]

# Human-readable labels for the UI (covers all possible selected features)
FEATURE_LABELS = {
    "adult_mortality":                 "Adult Mortality (per 1,000 adults)",
    "income_composition_of_resources": "Income Composition / HDI (0–1)",
    "schooling":                       "Schooling (years)",
    "hiv/aids":                        "HIV/AIDS Deaths (per 1,000 pop.)",
    "bmi":                             "Average BMI",
    "gdp":                             "GDP per Capita (USD)",
    "percentage_expenditure":          "Health Expenditure (% of GDP)",
    "polio":                           "Polio Immunization (%)",
    "diphtheria":                      "Diphtheria Immunization (%)",
    "under_five_deaths":               "Under-Five Deaths (per 1,000)",
    "infant_deaths":                   "Infant Deaths (per 1,000)",
    "alcohol":                         "Alcohol Consumption (litres/capita)",
    "thinness_1_19_years":             "Thinness 1–19 years (%)",
    "thinness_5_9_years":              "Thinness 5–9 years (%)",
    "total_expenditure":               "Total Health Expenditure (%)",
    "measles":                         "Measles Cases (per 1,000)",
    "population":                      "Population",
    "year":                            "Year",
    "status":                          "Development Status (0=Developing, 1=Developed)",
}

# Preset values: [Developing country, Developed country]
PRESETS = {
    "Developing Country": {
        "adult_mortality":                 250.0,
        "income_composition_of_resources": 0.50,
        "schooling":                       9.0,
        "hiv/aids":                        3.5,
        "bmi":                             22.0,
        "gdp":                             2000.0,
        "percentage_expenditure":          100.0,
        "polio":                           75.0,
        "diphtheria":                      75.0,
        "status":                          0,
        # fallback medians for remaining features
        "_status_label": "Developing",
    },
    "Developed Country": {
        "adult_mortality":                 80.0,
        "income_composition_of_resources": 0.85,
        "schooling":                       16.0,
        "hiv/aids":                        0.1,
        "bmi":                             27.0,
        "gdp":                             35000.0,
        "percentage_expenditure":          3000.0,
        "polio":                           95.0,
        "diphtheria":                      95.0,
        "status":                          1,
        "_status_label": "Developed",
    },
}


# ── I/O helpers ───────────────────────────────────────────────

def save_pickle(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"  ✅ Saved: {path}")


def load_pickle(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required artifact not found: {path}\n"
            "Run `python train.py` first to generate all artifacts."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def save_metadata(meta: dict):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with open(METADATA_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  ✅ Saved: {METADATA_PATH}")


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"metadata.json not found at {METADATA_PATH}\n"
            "Run `python train.py` first."
        )
    with open(METADATA_PATH) as f:
        return json.load(f)


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same column-name cleaning used during training."""
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace("-", "_")
    )
    return df


def check_artifacts():
    """Return True if all required artifacts exist."""
    required = [MODEL_PATH, IMPUTER_PATH, SCALER_PATH,
                FEATURES_PATH, FEAT_ORDER_PATH, METADATA_PATH]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        return False, missing
    return True, []
