"""
predict.py
----------
Inference pipeline for the WHO Life Expectancy model.

Usage (standalone):
    python predict.py

Usage (from app.py):
    from predict import Predictor
    p = Predictor()
    result = p.predict({"adult_mortality": 100, "schooling": 12, ...})
"""

from pathlib import Path
import numpy as np
import pandas as pd

from utils import (
    MODEL_PATH, IMPUTER_PATH, SCALER_PATH,
    FEATURES_PATH, FEAT_ORDER_PATH, METADATA_PATH,
    load_pickle, load_metadata, check_artifacts,
)


class Predictor:
    """
    Loads all training artifacts once and exposes a `.predict()` method
    that accepts a dict of selected-feature values and returns the
    predicted life expectancy (clipped to a realistic range).
    """

    def __init__(self):
        ok, missing = check_artifacts()
        if not ok:
            raise FileNotFoundError(
                "Missing training artifacts:\n  " + "\n  ".join(missing) +
                "\n\nRun `python train.py` first."
            )

        self.model             = load_pickle(MODEL_PATH)
        self.imputer           = load_pickle(IMPUTER_PATH)
        self.scaler            = load_pickle(SCALER_PATH)
        self.selected_features = load_pickle(FEATURES_PATH)
        self.all_features      = load_pickle(FEAT_ORDER_PATH)
        self.meta              = load_metadata()

        # Pre-compute global medians for filling un-supplied features
        self._global_medians = self.meta.get("global_medians", {})
        self._feature_stats  = self.meta.get("feature_stats", {})

    # ── Public interface ──────────────────────────────────────

    @property
    def best_model_name(self) -> str:
        return self.meta.get("best_model_name", "Unknown")

    @property
    def best_r2(self) -> float:
        return self.meta.get("best_r2", 0.0)

    @property
    def feature_stats(self) -> dict:
        return self._feature_stats

    def predict(self, input_dict: dict) -> dict:
        """
        Parameters
        ----------
        input_dict : dict
            Keys are selected feature names, values are floats/ints.
            Any missing keys are filled with training medians.

        Returns
        -------
        dict with keys:
            prediction  – float, predicted life expectancy (years)
            bar_pct     – float in [0, 100], for a progress-bar widget
            model_name  – str
            r2          – float
            error       – str or None
        """
        try:
            self._validate(input_dict)

            # 1. Build a full-feature row with median fill for missing cols
            row = {f: self._global_medians.get(f, 0.0) for f in self.all_features}
            for k, v in input_dict.items():
                if k in row:
                    row[k] = float(v)

            # 2. Apply imputer (fitted on training data)
            row_df = pd.DataFrame([row])[self.all_features]
            row_imp = pd.DataFrame(
                self.imputer.transform(row_df),
                columns=self.all_features,
            )

            # 3. Use only selected features (tree models – no scaling needed)
            row_sel = row_imp[self.selected_features]

            # 4. Predict and clip to realistic range (30–90 years)
            raw_pred = float(self.model.predict(row_sel)[0])
            pred = float(np.clip(raw_pred, 30.0, 90.0))

            bar_pct = max(0.0, min(100.0, (pred - 30.0) / 60.0 * 100.0))

            return {
                "prediction": round(pred, 2),
                "bar_pct":    round(bar_pct, 1),
                "model_name": self.best_model_name,
                "r2":         self.best_r2,
                "error":      None,
            }

        except Exception as exc:
            return {
                "prediction": None,
                "bar_pct":    0.0,
                "model_name": self.best_model_name,
                "r2":         self.best_r2,
                "error":      str(exc),
            }

    # ── Validation ────────────────────────────────────────────

    def _validate(self, input_dict: dict):
        for feat, val in input_dict.items():
            if feat not in self.all_features:
                raise ValueError(f"Unknown feature: '{feat}'")
            try:
                float(val)
            except (TypeError, ValueError):
                raise ValueError(f"Feature '{feat}' must be numeric, got: {val!r}")

        # Range check against training data stats
        for feat, val in input_dict.items():
            stats = self._feature_stats.get(feat)
            if stats is None:
                continue
            fval = float(val)
            lo, hi = stats["min"], stats["max"]
            # Allow ±20% outside training range before warning
            span = max(hi - lo, 1e-6)
            if fval < lo - 0.2 * span or fval > hi + 0.2 * span:
                import warnings
                warnings.warn(
                    f"Value {fval} for '{feat}' is outside the training range "
                    f"[{lo:.2f}, {hi:.2f}]. Prediction may be unreliable.",
                    UserWarning,
                    stacklevel=2,
                )


# ── Quick smoke-test when run directly ───────────────────────

if __name__ == "__main__":
    print("Loading predictor …")
    p = Predictor()
    print(f"Best model: {p.best_model_name}  (R² = {p.best_r2})")
    print(f"Selected features: {p.selected_features}")

    # Example: typical developing-country values
    sample = {
        "adult_mortality":                 200.0,
        "income_composition_of_resources": 0.55,
        "schooling":                       10.0,
        "hiv/aids":                        2.0,
        "bmi":                             22.0,
    }

    result = p.predict(sample)
    if result["error"]:
        print(f"❌ Error: {result['error']}")
    else:
        print(f"\n✅ Predicted Life Expectancy: {result['prediction']} years")
        print(f"   Bar: {result['bar_pct']}%")
