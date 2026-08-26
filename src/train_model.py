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


def train_model(model_type="random_forest"):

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

    # Select the model and artifact location
    if model_type == "linear_regression":

        model = LinearRegression()
        model_file = "models/linear_regression/sales_model.joblib"

    elif model_type == "random_forest":

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
        model_file = "models/random_forest/sales_model.joblib"

    else:
        raise ValueError(
            "Invalid model type. Use linear_regression or random_forest."
        )

    # Create the model directory automatically
    os.makedirs(
        os.path.dirname(model_file),
        exist_ok=True
    )

    # Start an MLflow experiment run
    with mlflow.start_run():

        # Log parameters
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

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

        # Log metrics to MLflow
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2_score", r2)

        # Save the model in its own versioned folder
        joblib.dump(model, model_file)

        print(f"\nModel artifact saved to: {model_file}")

        # Log the model to MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            name="sales_model"
        )

        print("Model logged to MLflow!")


if __name__ == "__main__":
    train_model("linear_regression")