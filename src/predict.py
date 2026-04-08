# src/predict.py
import numpy as np
import pandas as pd
import joblib
from src.train import ALL_NUM_COLS, build_poly_matrix

MODEL_DIR = "model"


def predict_price(location, sqft, bath, bhk, model_type="linear"):

    columns = joblib.load(f"{MODEL_DIR}/model_columns.pkl")

    row = {col: 0 for col in columns}
    row['total_sqft']   = sqft
    row['bath']         = bath
    row['bhk']          = bhk
    row['sqft_per_bhk'] = sqft / bhk
    row['log_sqft']     = np.log1p(sqft)

    loc_col = location.strip()
    if loc_col in row:
        row[loc_col] = 1

    df_input = pd.DataFrame([row])

    if model_type == "linear":
        model    = joblib.load(f"{MODEL_DIR}/linear_model.pkl")
        pred_log = model.predict(df_input)[0]

    elif model_type == "poly":
        poly_tf    = joblib.load(f"{MODEL_DIR}/poly_transform.pkl")
        scaler     = joblib.load(f"{MODEL_DIR}/poly_scaler.pkl")
        poly_model = joblib.load(f"{MODEL_DIR}/poly_model.pkl")
        X_poly     = build_poly_matrix(df_input, poly_tf, scaler, fit=False)
        pred_log   = poly_model.predict(X_poly)[0]

    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Use 'linear' or 'poly'.")

    return round(float(np.expm1(pred_log)), 2)