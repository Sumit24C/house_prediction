from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def evaluate_models(linear_model, poly_model, poly, X_test, y_test):
    
    # Linear Prediction
    linear_pred = linear_model.predict(X_test)

    # Polynomial Prediction
    numeric_cols = ['total_sqft', 'bath', 'bhk']
    X_test_poly = poly.transform(X_test[numeric_cols])
    poly_pred = poly_model.predict(X_test_poly)

    print("Linear Regression Performance")
    print("R2 Score:", r2_score(y_test, linear_pred))
    print("MSE:", mean_squared_error(y_test, linear_pred))
    print("MAE:", mean_absolute_error(y_test, linear_pred))

    print("\nPolynomial Regression Performance")
    print("R2 Score:", r2_score(y_test, poly_pred))
    print("MSE:", mean_squared_error(y_test, poly_pred))
    print("MAE:", mean_absolute_error(y_test, poly_pred))