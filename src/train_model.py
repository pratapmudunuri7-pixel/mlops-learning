import os
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


X_FILE = "data/processed/X.csv"
Y_FILE = "data/processed/y.csv"


def train_model(model_type="random_forest", model_path=None):

    # Load prepared data
    X = pd.read_csv(X_FILE)
    y = pd.read_csv(Y_FILE).squeeze()

    print("Starting model training...")
    print("Model type:", model_type)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nTraining data:", X_train.shape)
    print("Testing data:", X_test.shape)

    # Select the model
    if model_type == "linear_regression":

        model = LinearRegression()

        default_model_file = (
            "models/linear_regression/sales_model.joblib"
        )

    elif model_type == "random_forest":

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

        default_model_file = (
            "models/random_forest/sales_model.joblib"
        )

    else:
        raise ValueError(
            "Invalid model type. "
            "Use linear_regression or random_forest."
        )

    # Use a custom path for candidate models if provided
    if model_path is None:
        model_file = default_model_file
    else:
        model_file = model_path

    # Create directory automatically
    os.makedirs(
        os.path.dirname(model_file),
        exist_ok=True
    )

    # Start MLflow experiment run
    with mlflow.start_run():

        # Log parameters
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("model_path", model_file)

        if model_type == "random_forest":
            mlflow.log_param("n_estimators", 100)

        # Train the model
        model.fit(X_train, y_train)

        print("\nModel training completed!")

        # Make predictions
        predictions = model.predict(X_test)

        # Evaluate the model
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        print("\nModel evaluation:")
        print("MAE:", mae)
        print("R2 Score:", r2)

        # Log metrics
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2_score", r2)

        # Save model
        joblib.dump(model, model_file)

        print(f"\nModel artifact saved to: {model_file}")

        # Log model to MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            name="sales_model"
        )

        print("Model logged to MLflow!")

    # Return useful information to the calling pipeline
    return {
        "model_path": model_file,
        "mae": mae,
        "r2_score": r2,
        "model_type": model_type
    }


if __name__ == "__main__":
    train_model("linear_regression")