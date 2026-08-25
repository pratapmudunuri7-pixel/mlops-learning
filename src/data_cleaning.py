import pandas as pd


INPUT_FILE = "data/sales.csv"
OUTPUT_FILE = "data/processed/cleaned_sales.csv"


def clean_data(input_file, output_file):
    # Read the raw data
    df = pd.read_csv(input_file)

    print("Starting data cleaning...")
    print("Original number of rows:", len(df))

    # Remove duplicate rows
    df = df.drop_duplicates()

    print("Rows after removing duplicates:", len(df))

    # Remove rows containing missing values
    df = df.dropna()

    print("Rows after handling missing values:", len(df))

    # Convert date column to datetime
    df["date"] = pd.to_datetime(df["date"])

    # Save cleaned data
    df.to_csv(output_file, index=False)

    print("\nData cleaning completed successfully!")
    print(f"Cleaned data saved to: {output_file}")


if __name__ == "__main__":
    clean_data(INPUT_FILE, OUTPUT_FILE)