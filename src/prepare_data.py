import pandas as pd


INPUT_FILE = "data/processed/features_sales.csv"
X_OUTPUT_FILE = "data/processed/X.csv"
Y_OUTPUT_FILE = "data/processed/y.csv"


def prepare_data(input_file, x_output_file, y_output_file):

    df = pd.read_csv(input_file)

    print("Preparing data for machine learning...")

    # Target column
    y = df["sales"]

    # Input features
    X = df.drop(columns=["sales"])

    print("\nInput features (X):")
    print(X.columns.tolist())

    print("\nTarget (y):")
    print("sales")

    print("\nX shape:", X.shape)
    print("y shape:", y.shape)

    # Save separately
    X.to_csv(x_output_file, index=False)
    y.to_csv(y_output_file, index=False)

    print("\nData preparation completed!")
    print(f"X saved to: {x_output_file}")
    print(f"y saved to: {y_output_file}")


if __name__ == "__main__":
    prepare_data(
        INPUT_FILE,
        X_OUTPUT_FILE,
        Y_OUTPUT_FILE
    )