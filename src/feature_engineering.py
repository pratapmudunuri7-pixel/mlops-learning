import pandas as pd


INPUT_FILE = "data/processed/cleaned_sales.csv"
OUTPUT_FILE = "data/processed/features_sales.csv"


def create_features(input_file, output_file):

    df = pd.read_csv(input_file)

    print("Starting feature engineering...")

    # Convert date column to datetime
    df["date"] = pd.to_datetime(df["date"])

    # Create new features from date
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day"] = df["date"].dt.day

    # Create discount percentage feature
    df["discount_percentage"] = (
        df["discount"] / df["price"]
    ) * 100

    print("\nFeatures created:")
    print([
        "month",
        "day_of_week",
        "day",
        "discount_percentage"
    ])

    # Remove original date column
    df = df.drop(columns=["date"])

    # Save feature dataset
    df.to_csv(output_file, index=False)

    print("\nFeature engineering completed!")
    print(f"Feature data saved to: {output_file}")


if __name__ == "__main__":
    create_features(INPUT_FILE, OUTPUT_FILE)