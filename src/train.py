import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

MODEL_DIR = "model"
PATHS = {
    "linear":    os.path.join(MODEL_DIR, "linear_model.pkl"),
    "poly_model":os.path.join(MODEL_DIR, "poly_model.pkl"),
    "poly_tf":   os.path.join(MODEL_DIR, "poly_transform.pkl"),
    "columns":   os.path.join(MODEL_DIR, "model_columns.pkl"),
    "split":     os.path.join(MODEL_DIR, "test_split.pkl"),  # save test set
}
NUMERIC_COLS = ['total_sqft', 'bath', 'bhk', 'sqft_per_bhk', 'log_sqft']

def models_exist():
    return all(os.path.exists(p) for p in PATHS.values())


def train_models(df, force_retrain=False):
    if not force_retrain and models_exist():
        print("Saved models found")
        linear     = joblib.load(PATHS["linear"])
        poly_model = joblib.load(PATHS["poly_model"])
        poly_tf    = joblib.load(PATHS["poly_tf"])
        columns    = joblib.load(PATHS["columns"])
        X_test, y_test_log = joblib.load(PATHS["split"])
        return linear, poly_model, poly_tf, columns, X_test, y_test_log, False

    print("No saved models found")
    os.makedirs(MODEL_DIR, exist_ok=True)

    X = df.drop(['price', 'log_price'], axis=1)
    y = df['log_price']

    X_train, X_test, y_train, y_test_log = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    columns = X.columns.tolist()

    linear = LinearRegression()
    linear.fit(X_train, y_train)

    poly_tf    = PolynomialFeatures(degree=2, include_bias=False)
    X_train_p  = poly_tf.fit_transform(X_train[NUMERIC_COLS])
    poly_model = LinearRegression()
    poly_model.fit(X_train_p, y_train)

    joblib.dump(linear,              PATHS["linear"])
    joblib.dump(poly_model,          PATHS["poly_model"])
    joblib.dump(poly_tf,             PATHS["poly_tf"])
    joblib.dump(columns,             PATHS["columns"])
    joblib.dump((X_test, y_test_log),PATHS["split"])
    print("✓  Models saved to disk.")

    return linear, poly_model, poly_tf, columns, X_test, y_test_log, True