"""
train.py
--------
Full WHO Life Expectancy training pipeline.

Usage:
    python train.py                         # expects data/life_expectancy.csv
    python train.py --data path/to/file.csv
"""

import os
import sys
import argparse
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – safe for CI/server
import matplotlib.pyplot as plt

from sklearn.model_selection   import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing     import LabelEncoder, StandardScaler
from sklearn.linear_model      import LinearRegression, Ridge
from sklearn.tree               import DecisionTreeRegressor
from sklearn.ensemble           import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics            import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute             import SimpleImputer
import xgboost  as xgb
import lightgbm as lgb

from utils import (
    SEED, TARGET, EXCLUDE_COLS,
    MODEL_PATH, IMPUTER_PATH, SCALER_PATH,
    FEATURES_PATH, FEAT_ORDER_PATH, ARTIFACTS,
    save_pickle, save_metadata,
)

warnings.filterwarnings("ignore")

# ── Seed everything ───────────────────────────────────────────
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)


# ════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ════════════════════════════════════════════════════════════════

def load_data(csv_path: str) -> pd.DataFrame:
    print(f"\n📂 Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"   Raw shape: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ════════════════════════════════════════════════════════════════
# 2. CLEAN DATA
# ════════════════════════════════════════════════════════════════

def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    print("\n🧹 Cleaning data …")
    df = df.copy()

    # 2.1 Standardise column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace("-", "_")
    )

    # 2.2 Rename target column (handles possible "Life expectancy " with trailing space)
    df = df.rename(columns={"life_expectancy": TARGET})

    # 2.3 Drop rows with missing target (≈10 rows in WHO dataset)
    before = len(df)
    df = df.dropna(subset=[TARGET])
    print(f"   Dropped {before - len(df)} rows with missing target → {len(df)} rows remain")

    # 2.4 Encode Status: Developing → 0, Developed → 1
    if "status" in df.columns:
        le = LabelEncoder()
        df["status"] = le.fit_transform(df["status"])

    # 2.5 Define feature list (exclude country + target)
    features = [c for c in df.columns if c not in EXCLUDE_COLS]
    print(f"   Feature columns ({len(features)}): {features}")

    # 2.6 Report missing values before imputation (imputation happens post-split)
    missing = df[features].isna().sum()
    top_missing = missing[missing > 0].sort_values(ascending=False)
    if not top_missing.empty:
        print(f"\n   Missing values in {len(top_missing)} features:")
        print(top_missing.to_string())
    else:
        print("   No missing values in features.")

    return df, features


# ════════════════════════════════════════════════════════════════
# 3. SPLIT + IMPUTE + SCALE + FEATURE SELECTION
# ════════════════════════════════════════════════════════════════

def prepare_pipeline(df: pd.DataFrame, features: list):
    print("\n⚙️  Preparing pipeline …")

    X = df[features].copy()
    y = df[TARGET].copy()

    # 3.1 Train / test split FIRST (avoid leakage)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    print(f"   Train: {X_train_raw.shape}   Test: {X_test_raw.shape}")

    # 3.2 Impute on TRAINING data only
    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(
        imputer.fit_transform(X_train_raw),
        columns=features, index=X_train_raw.index
    )
    X_test_imp = pd.DataFrame(
        imputer.transform(X_test_raw),
        columns=features, index=X_test_raw.index
    )

    # 3.3 Scale on TRAINING data only (for linear models)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_imp),
        columns=features, index=X_train_imp.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_imp),
        columns=features, index=X_test_imp.index
    )

    # 3.4 Feature importance via RF on training data only (no leakage)
    print("   Running feature-importance analysis …")
    selector_rf = RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1)
    selector_rf.fit(X_train_imp, y_train)

    importances = pd.Series(selector_rf.feature_importances_, index=features)
    importances_sorted = importances.sort_values(ascending=False)

    # Keep top 5 features (matches notebook logic)
    selected_features = importances_sorted.head(5).index.tolist()
    print(f"\n   Selected features (top 5 by importance):")
    for f, imp in importances_sorted.head(5).items():
        print(f"     {f:<42} {imp:.4f}")

    # 3.5 Plot and save feature importance chart
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    importances_sorted.plot(kind="bar", color="#4C72B0", ax=ax)
    threshold = importances.mean()
    ax.axhline(threshold, color="red", linestyle="--",
               label=f"Mean threshold = {threshold:.4f}")
    ax.set_title("Feature Importance (Training Set Only)")
    ax.set_ylabel("Importance")
    ax.legend()
    plt.tight_layout()
    fig.savefig(ARTIFACTS / "feature_importance.png", dpi=120)
    plt.close()

    # 3.6 Prepare model-ready datasets
    X_train_linear = X_train_scaled[selected_features]
    X_test_linear  = X_test_scaled[selected_features]
    X_train_tree   = X_train_imp[selected_features]
    X_test_tree    = X_test_imp[selected_features]

    return (imputer, scaler, selected_features, features,
            X_train_linear, X_test_linear,
            X_train_tree, X_test_tree,
            y_train, y_test)


# ════════════════════════════════════════════════════════════════
# 4. MODEL TRAINING & EVALUATION
# ════════════════════════════════════════════════════════════════

def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    rmse  = np.sqrt(mean_squared_error(y_te, y_pred))
    mae   = mean_absolute_error(y_te, y_pred)
    r2    = r2_score(y_te, y_pred)
    cv_r2 = cross_val_score(model, X_tr, y_tr, cv=5, scoring="r2", n_jobs=-1)

    print(f"   [{name}]  RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}"
          f"  CV-R²={cv_r2.mean():.4f}±{cv_r2.std():.4f}")

    return {
        "Model":          name,
        "RMSE":           rmse,
        "MAE":            mae,
        "R²":             r2,
        "CV R² (mean)":   cv_r2.mean(),
        "CV R² (std)":    cv_r2.std(),
        "predictions":    y_pred,
        "model_obj":      model,
    }


def train_all_models(X_train_linear, X_test_linear,
                     X_train_tree, X_test_tree,
                     y_train, y_test):
    print("\n🤖 Training baseline models …")
    results = []

    # Linear models (scaled data)
    results.append(evaluate_model(
        "Linear Regression", LinearRegression(),
        X_train_linear, y_train, X_test_linear, y_test))

    results.append(evaluate_model(
        "Ridge Regression", Ridge(alpha=1.0),
        X_train_linear, y_train, X_test_linear, y_test))

    # Tree-based models (unscaled data)
    results.append(evaluate_model(
        "Decision Tree", DecisionTreeRegressor(random_state=SEED),
        X_train_tree, y_train, X_test_tree, y_test))

    results.append(evaluate_model(
        "Random Forest",
        RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
        X_train_tree, y_train, X_test_tree, y_test))

    results.append(evaluate_model(
        "Gradient Boosting", GradientBoostingRegressor(random_state=SEED),
        X_train_tree, y_train, X_test_tree, y_test))

    results.append(evaluate_model(
        "XGBoost",
        xgb.XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0),
        X_train_tree, y_train, X_test_tree, y_test))

    results.append(evaluate_model(
        "LightGBM",
        lgb.LGBMRegressor(random_state=SEED, verbose=-1),
        X_train_tree, y_train, X_test_tree, y_test))

    return results


def tune_models(X_train_tree, X_test_tree, y_train, y_test, results):
    print("\n🔧 Hyperparameter tuning (RF, XGBoost, LightGBM) …")

    # ── Random Forest ─────────────────────────────────────────
    print("   Tuning Random Forest …")
    rf_params = {
        "n_estimators":      [100, 200, 300, 500],
        "max_depth":         [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
    }
    rf_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        param_distributions=rf_params, n_iter=15, cv=5,
        scoring="r2", random_state=SEED, n_jobs=-1,
    )
    rf_search.fit(X_train_tree, y_train)
    results.append(evaluate_model(
        "Random Forest (tuned)", rf_search.best_estimator_,
        X_train_tree, y_train, X_test_tree, y_test))
    print(f"   Best RF params: {rf_search.best_params_}")

    # ── XGBoost ───────────────────────────────────────────────
    print("   Tuning XGBoost …")
    xgb_params = {
        "n_estimators":    [100, 200, 300],
        "max_depth":       [3, 4, 5, 6],
        "learning_rate":   [0.03, 0.05, 0.1],
        "subsample":       [0.8, 0.9, 1.0],
        "colsample_bytree":[0.8, 0.9, 1.0],
    }
    xgb_search = RandomizedSearchCV(
        xgb.XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0),
        param_distributions=xgb_params, n_iter=15, cv=5,
        scoring="r2", random_state=SEED, n_jobs=-1,
    )
    xgb_search.fit(X_train_tree, y_train)
    results.append(evaluate_model(
        "XGBoost (tuned)", xgb_search.best_estimator_,
        X_train_tree, y_train, X_test_tree, y_test))
    print(f"   Best XGB params: {xgb_search.best_params_}")

    # ── LightGBM ──────────────────────────────────────────────
    print("   Tuning LightGBM …")
    lgb_params = {
        "n_estimators":      [100, 200, 300],
        "num_leaves":        [15, 31, 50, 70],
        "learning_rate":     [0.03, 0.05, 0.1],
        "min_child_samples": [10, 20, 30],
        "subsample":         [0.8, 0.9, 1.0],
    }
    lgb_search = RandomizedSearchCV(
        lgb.LGBMRegressor(random_state=SEED, verbose=-1),
        param_distributions=lgb_params, n_iter=15, cv=5,
        scoring="r2", random_state=SEED, n_jobs=-1,
    )
    lgb_search.fit(X_train_tree, y_train)
    results.append(evaluate_model(
        "LightGBM (tuned)", lgb_search.best_estimator_,
        X_train_tree, y_train, X_test_tree, y_test))
    print(f"   Best LGB params: {lgb_search.best_params_}")

    return results


def select_best_model(results):
    results_df = (
        pd.DataFrame([
            {k: v for k, v in r.items() if k not in ("predictions", "model_obj")}
            for r in results
        ])
        .set_index("Model")
        .sort_values("R²", ascending=False)
    )

    print("\n📊 Model comparison:\n")
    print(results_df[["R²", "RMSE", "MAE", "CV R² (mean)", "CV R² (std)"]].to_string())

    best_name   = results_df["R²"].idxmax()
    best_result = next(r for r in results if r["Model"] == best_name)
    print(f"\n🏆 Best model: {best_name}  (R² = {best_result['R²']:.4f})")

    # Save comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, metric, color in zip(
            axes, ["R²", "RMSE", "MAE"], ["#4C72B0", "#DD8452", "#55A868"]):
        results_df[metric].sort_values(ascending=(metric != "R²")).plot(
            kind="barh", ax=ax, color=color, edgecolor="white")
        ax.set_title(f"Model {metric}", fontweight="bold")
        ax.set_xlabel(metric)
    plt.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(ARTIFACTS / "model_comparison.png", dpi=120)
    plt.close()

    return best_result["model_obj"], best_name, best_result["R²"], results_df


# ════════════════════════════════════════════════════════════════
# 5. SAVE ARTIFACTS
# ════════════════════════════════════════════════════════════════

def save_all_artifacts(model, imputer, scaler, selected_features, all_features,
                       best_name, best_r2, df, results_df):
    print("\n💾 Saving artifacts …")

    save_pickle(model,             MODEL_PATH)
    save_pickle(imputer,           IMPUTER_PATH)
    save_pickle(scaler,            SCALER_PATH)
    save_pickle(selected_features, FEATURES_PATH)
    save_pickle(all_features,      FEAT_ORDER_PATH)

    # Compute per-feature stats (median, min, max) for UI defaults
    feature_stats = {}
    for feat in selected_features:
        feature_stats[feat] = {
            "median": float(df[feat].median()),
            "min":    float(df[feat].min()),
            "max":    float(df[feat].max()),
        }

    # Compute global medians for all features (used in predict.py as fill values)
    global_medians = {f: float(df[f].median()) for f in all_features}

    meta = {
        "best_model_name":   best_name,
        "best_r2":           round(best_r2, 4),
        "selected_features": selected_features,
        "all_features":      all_features,
        "feature_stats":     feature_stats,
        "global_medians":    global_medians,
        "model_comparison":  results_df[["R²", "RMSE", "MAE"]].round(4).to_dict(),
    }
    save_metadata(meta)

    print("\n✅ All artifacts saved to ./artifacts/")
    print(f"✅ Model saved to {MODEL_PATH}")


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════

def main(csv_path: str):
    print("=" * 60)
    print(" WHO Life Expectancy — Training Pipeline")
    print("=" * 60)

    df_raw = load_data(csv_path)
    df, features = clean_data(df_raw)

    (imputer, scaler, selected_features, all_features,
     X_train_linear, X_test_linear,
     X_train_tree, X_test_tree,
     y_train, y_test) = prepare_pipeline(df, features)

    results = train_all_models(
        X_train_linear, X_test_linear,
        X_train_tree, X_test_tree,
        y_train, y_test,
    )
    results = tune_models(X_train_tree, X_test_tree, y_train, y_test, results)

    best_model, best_name, best_r2, results_df = select_best_model(results)

    save_all_artifacts(
        best_model, imputer, scaler, selected_features, all_features,
        best_name, best_r2, df, results_df,
    )

    print("\n🎉 Training complete! Run `python app.py` to launch the GUI.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train WHO Life Expectancy model")
    parser.add_argument(
        "--data",
        default="data/life_expectancy.csv",
        help="Path to the WHO Life Expectancy CSV file",
    )
    args = parser.parse_args()

    if not Path(args.data).exists():
        print(f"❌ Data file not found: {args.data}")
        print("   Download it from Kaggle:")
        print("   https://www.kaggle.com/datasets/kumarajarshi/life-expectancy-who")
        print(f"   Then place it at: {args.data}")
        sys.exit(1)

    main(args.data)
