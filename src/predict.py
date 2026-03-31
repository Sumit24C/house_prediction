import pandas as pd
import joblib

def predict_price(location, sqft, bath, bhk, model_type="linear"):
    columns = joblib.load("model/model_columns.pkl")

    data = {col: 0 for col in columns}
    data['total_sqft'] = sqft
    data['bath'] = bath
    data['bhk'] = bhk

    if location in data:
        data[location] = 1

    df = pd.DataFrame([data])

    if model_type == "linear":
        model = joblib.load("model/linear_model.pkl")
        return model.predict(df)[0]

    elif model_type == "poly":
        poly_model = joblib.load("model/poly_model.pkl")
        poly = joblib.load("model/poly_transform.pkl")

        numeric_cols = ['total_sqft', 'bath', 'bhk']
        df_poly = poly.transform(df[numeric_cols])

        return poly_model.predict(df_poly)[0]