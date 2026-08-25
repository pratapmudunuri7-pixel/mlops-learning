import pandas as pd
import joblib


MODEL_FILE = "models/sales_model.joblib"


def make_prediction():

    # Load the saved trained model
    model = joblib.load(MODEL_FILE)

    print("Model loaded successfully!")

    # New data for prediction
    new_data = pd.DataFrame({
        "store_id": [101],
        "product_id": [1001],
        "price": [100],
        "discount": [10],
        "month": [8],
        "day_of_week": [2],
        "day": [26],
        "discount_percentage": [10]
    })

    # Predict sales
    prediction = model.predict(new_data)

    print("\nNew input data:")
    print(new_data)

    print("\nPredicted sales:")
    print(prediction[0])


if __name__ == "__main__":
    make_prediction()