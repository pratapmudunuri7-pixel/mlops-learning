import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


X_FILE = "data/processed/X.csv"
Y_FILE = "data/processed/y.csv"
MODEL_FILE = "models/sales_model.joblib"


def train_model():

    # Load prepared data
    X = pd.read_csv(X_FILE)
    y = pd.read_csv(Y_FILE).squeeze()

    print("Starting model training...")

    # Split data into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nTraining data:", X_train.shape)
    print("Testing data:", X_test.shape)

    # Create model
    model = LinearRegression()

    # Train model
    model.fit(X_train, y_train)

    print("\nModel training completed!")

    # Save trained model as an artifact
    joblib.dump(model, MODEL_FILE)

    print(f"Model saved to: {MODEL_FILE}")

    # Make predictions on test data
    predictions = model.predict(X_test)

    # Evaluate model
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\nModel evaluation:")
    print("MAE:", mae)
    print("R2 Score:", r2)


if __name__ == "__main__":
    train_model()