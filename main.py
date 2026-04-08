# main.py  (updated signature — scaler added)
import sys
from src.preprocess import load_and_clean_data
from src.train      import train_models
from src.evaluate   import evaluate_models
from src.predict    import predict_price


def main():
    force_retrain = '--retrain' in sys.argv
    data_path     = "data/Bengaluru_House_Data.csv"

    print("Loading and cleaning data …")
    df = load_and_clean_data(data_path)
    print(f"Data cleaned → {df.shape[0]:,} rows, {df.shape[1]} columns\n")

    linear_model, poly_model, poly_tf, scaler, columns, X_test, y_test_log, trained = \
        train_models(df, force_retrain=force_retrain)

    if trained:
        print("Training complete.\n")

    print("Evaluating models …")
    evaluate_models(linear_model, poly_model, poly_tf, scaler, X_test, y_test_log)

    print("Sample Predictions (location='Kothanur', 1200 sqft, 2 bath, 2 BHK):")
    for mtype in ("linear", "poly"):
        price = predict_price("Kothanur", sqft=1200, bath=2, bhk=2, model_type=mtype)
        print(f"  {mtype.capitalize():>10} → ₹ {price:.2f} Lakhs")


if __name__ == "__main__":
    main()