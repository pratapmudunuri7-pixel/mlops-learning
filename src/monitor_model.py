import os
import sys
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error

# Allow importing train_model.py from the same src folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_model import train_model


MODEL_PATH = "models/linear_regression/sales_model.joblib"
X_TEST_PATH = "data/processed/X.csv"
Y_TEST_PATH = "data/processed/y.csv"

MAE_THRESHOLD = 20.0


def monitor_model():
    print("Starting model performance monitoring...\n")

    # Load current model
    model = joblib.load(MODEL_PATH)

    # Load evaluation data
    X = pd.read_csv(X_TEST_PATH)
    y = pd.read_csv(Y_TEST_PATH).squeeze("columns")

    # Make predictions
    predictions = model.predict(X)

    # Calculate current performance
    mae = mean_absolute_error(y, predictions)

    print(f"Current Model MAE: {mae:.4f}")
    print(f"MAE Threshold: {MAE_THRESHOLD}")

    # Decide whether retraining is needed
    if mae > MAE_THRESHOLD:
        print("\n⚠ Model performance is below the required threshold!")
        print("Automatic retraining triggered...\n")

        train_model("linear_regression")

        print("\nRetraining completed successfully!")

    else:
        print("\n✓ Model performance is acceptable.")
        print("No retraining is required.")


if __name__ == "__main__":
    monitor_model()