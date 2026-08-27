import os
import shutil
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error


X_TEST_PATH = "data/processed/X.csv"
Y_TEST_PATH = "data/processed/y.csv"


def evaluate_model(model_path, X, y):
    """Load a model and calculate its MAE."""
    model = joblib.load(model_path)

    predictions = model.predict(X)

    mae = mean_absolute_error(y, predictions)

    return mae


def compare_models(current_model_path, candidate_model_path):
    print("Starting model comparison...\n")

    # Load evaluation data
    X = pd.read_csv(X_TEST_PATH)
    y = pd.read_csv(Y_TEST_PATH).squeeze("columns")

    # Evaluate both models
    current_mae = evaluate_model(
        current_model_path,
        X,
        y
    )

    candidate_mae = evaluate_model(
        candidate_model_path,
        X,
        y
    )

    print(f"Current Model MAE: {current_mae:.4f}")
    print(f"Candidate Model MAE: {candidate_mae:.4f}")

    # Compare models
    if candidate_mae < current_mae:
        print("\n✓ Candidate model is better!")
        print("Decision: PROMOTING NEW MODEL")

        # Replace current model with the better candidate
        os.makedirs(
            os.path.dirname(current_model_path),
            exist_ok=True
        )

        shutil.copy2(
            candidate_model_path,
            current_model_path
        )

        print(
            f"Candidate model promoted to: "
            f"{current_model_path}"
        )

        return "promote_candidate"

    else:
        print("\n✓ Current model is better or equal.")
        print("Decision: KEEPING CURRENT MODEL")

        return "keep_current"


if __name__ == "__main__":

    CURRENT_MODEL_PATH = (
        "models/linear_regression/sales_model.joblib"
    )

    CANDIDATE_MODEL_PATH = (
        "models/random_forest/sales_model.joblib"
    )

    compare_models(
        CURRENT_MODEL_PATH,
        CANDIDATE_MODEL_PATH
    )