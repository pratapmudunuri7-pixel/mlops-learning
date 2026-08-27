import os
import sys
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_model import train_model
from compare_models import compare_models


CURRENT_MODEL_PATH = "models/linear_regression/sales_model.joblib"

X_TEST_PATH = "data/processed/X.csv"
Y_TEST_PATH = "data/processed/y.csv"

MAE_THRESHOLD = 20.0


def monitor_model():
    print("Starting model performance monitoring...\n")

    # Load current model
    model = joblib.load(CURRENT_MODEL_PATH)

    # Load evaluation data
    X = pd.read_csv(X_TEST_PATH)
    y = pd.read_csv(Y_TEST_PATH).squeeze("columns")

    # Evaluate current model
    predictions = model.predict(X)
    current_mae = mean_absolute_error(y, predictions)

    print(f"Current Model MAE: {current_mae:.4f}")
    print(f"MAE Threshold: {MAE_THRESHOLD}")

    # Check whether retraining is required
    if current_mae > MAE_THRESHOLD:

        print("\n⚠ Model performance is below the required threshold!")
        print("Training a candidate model...\n")

        candidate_path = (
            "models/candidate/sales_model.joblib"
        )

        # Train candidate without replacing current model
        train_model(
            model_type="random_forest",
            model_path=candidate_path
        )

        print("\nCandidate model training completed!")

        # Compare current model with candidate
        decision = compare_models(
            current_model_path=CURRENT_MODEL_PATH,
            candidate_model_path=candidate_path
        )

        print(f"\nFinal decision: {decision}")

    else:
        print("\n✓ Model performance is acceptable.")
        print("No retraining is required.")


if __name__ == "__main__":
    monitor_model()