from src.preprocess import load_and_clean_data
from src.train import train_models
from src.evaluate import evaluate_models
from src.predict import predict_price

def main():
    data_path = "data/Bengaluru_House_Data.csv"

    print("Loading and cleaning data...")
    df = load_and_clean_data(data_path)
    print("Data cleaned")

    print("Training models...")
    linear_model, poly_model, poly, X_test, y_test = train_models(df)
    print("Training finished")

    print("Evaluating models...")
    evaluate_models(linear_model, poly_model, poly, X_test, y_test)
    print("Done")

    print("\nSample Prediction:")
    price = predict_price("Kothanur", 1200, 2, 2)
    print("Predicted Price:", price)

if __name__ == "__main__":
    main()