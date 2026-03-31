from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import joblib

def train_models(df):
    X = df.drop('price', axis=1)
    y = df['price']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=10
    )

    # Linear Regression
    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)

    # Polynomial Regression (only numeric features)
    numeric_cols = ['total_sqft', 'bath', 'bhk']
    poly = PolynomialFeatures(degree=2)

    X_train_poly = poly.fit_transform(X_train[numeric_cols])
    X_test_poly = poly.transform(X_test[numeric_cols])

    poly_model = LinearRegression()
    poly_model.fit(X_train_poly, y_train)

    # Save models
    joblib.dump(linear_model, "model/linear_model.pkl")
    joblib.dump(poly_model, "model/poly_model.pkl")
    joblib.dump(poly, "model/poly_transform.pkl")
    joblib.dump(X.columns, "model/model_columns.pkl")

    return linear_model, poly_model, poly, X_test, y_test