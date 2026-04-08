# src/train.py
import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline

MODEL_DIR = "model"

# ── Feature groups ────────────────────────────────────────────────────────────
# Only RAW, non-redundant numerics go into poly expansion.
# log_sqft and sqft_per_bhk are EXCLUDED to prevent:
#   - log_sqft²  → no physical meaning, causes "double-bend"
#   - total_sqft * sqft_per_bhk → near-perfect multicollinearity
POLY_COLS    = ['total_sqft', 'bath', 'bhk']
ALL_NUM_COLS = ['total_sqft', 'bath', 'bhk', 'sqft_per_bhk', 'log_sqft']

PATHS = {
    "linear":     os.path.join(MODEL_DIR, "linear_model.pkl"),
    "poly_model": os.path.join(MODEL_DIR, "poly_model.pkl"),
    "poly_tf":    os.path.join(MODEL_DIR, "poly_transform.pkl"),
    "scaler":     os.path.join(MODEL_DIR, "poly_scaler.pkl"),      # NEW
    "columns":    os.path.join(MODEL_DIR, "model_columns.pkl"),
    "split":      os.path.join(MODEL_DIR, "test_split.pkl"),
}


def models_exist():
    return all(os.path.exists(p) for p in PATHS.values())


def build_poly_matrix(X, poly_tf, scaler, fit=False):
    """
    Safe polynomial matrix construction:
      1. Scale POLY_COLS to [-3, 3] range BEFORE squaring  → prevents 6M vs 4 gap
      2. Expand only 3 raw numeric cols (no log_sqft, no sqft_per_bhk) → no multicollinearity
      3. Keep log_sqft, sqft_per_bhk, and location dummies unscaled & appended as-is
         (they are already well-behaved / binary)
    """
    location_cols  = [c for c in X.columns if c not in ALL_NUM_COLS]
    passthrough_cols = ['sqft_per_bhk', 'log_sqft']   # useful but excluded from poly

    # Step 1 — Scale raw poly cols
    if fit:
        scaled_poly_cols = scaler.fit_transform(X[POLY_COLS])
        num_poly         = poly_tf.fit_transform(scaled_poly_cols)
    else:
        scaled_poly_cols = scaler.transform(X[POLY_COLS])
        num_poly         = poly_tf.transform(scaled_poly_cols)

    # Step 2 — Stack: poly features | passthrough numerics | location dummies
    passthrough = X[passthrough_cols].values
    loc_matrix  = X[location_cols].values
    return np.hstack([num_poly, passthrough, loc_matrix])


def train_models(df, force_retrain=False):
    X = df.drop(['price', 'log_price'], axis=1)
    y = df['log_price']

    # ── Stale-model guard ─────────────────────────────────────────────────────
    if not force_retrain and models_exist():
        try:
            poly_model = joblib.load(PATHS["poly_model"])
            scaler     = joblib.load(PATHS["scaler"])
            poly_tf    = joblib.load(PATHS["poly_tf"])
            X_sample   = X.iloc[:1]
            expected   = build_poly_matrix(X_sample, poly_tf, scaler, fit=False).shape[1]
            if poly_model.n_features_in_ != expected:
                raise ValueError("Stale model — feature count mismatch")
            print("Saved models found — loading from disk.")
            linear              = joblib.load(PATHS["linear"])
            columns             = joblib.load(PATHS["columns"])
            X_test, y_test_log  = joblib.load(PATHS["split"])
            return linear, poly_model, poly_tf, scaler, columns, X_test, y_test_log, False
        except Exception as e:
            print(f"⚠️  {e} — retraining.")

    print("Training models …")
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test_log = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    columns = X.columns.tolist()

    # ── Linear regression (unchanged — full feature set) ─────────────────────
    linear = LinearRegression()
    linear.fit(X_train, y_train)

    # ── Polynomial regression (fixed) ────────────────────────────────────────
    scaler  = StandardScaler()                             # Fix 3: scale before squaring
    poly_tf = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = build_poly_matrix(X_train, poly_tf, scaler, fit=True)

    poly_model = Ridge(alpha=10.0)                         # Fix 2: Ridge not OLS
    poly_model.fit(X_train_poly, y_train)

    joblib.dump(linear,               PATHS["linear"])
    joblib.dump(poly_model,           PATHS["poly_model"])
    joblib.dump(poly_tf,              PATHS["poly_tf"])
    joblib.dump(scaler,               PATHS["scaler"])
    joblib.dump(columns,              PATHS["columns"])
    joblib.dump((X_test, y_test_log), PATHS["split"])
    print("✓  Models saved to disk.")

    return linear, poly_model, poly_tf, scaler, columns, X_test, y_test_log, True