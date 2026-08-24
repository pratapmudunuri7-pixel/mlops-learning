import pandas as pd


REQUIRED_COLUMNS = [
    "date",
    "store_id",
    "product_id",
    "price",
    "discount",
    "sales"
]


def validate_data(file_path):

    df = pd.read_csv(file_path)

    print("Starting data validation pipeline...")

    # Check required columns
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        print("❌ DATA VALIDATION FAILED!")
        print(f"Missing columns: {missing_columns}")
        return False

    # Check missing values
    missing_values = df.isnull().sum()

    if missing_values.sum() > 0:
        print("❌ DATA VALIDATION FAILED!")
        print("Missing values found:")
        print(missing_values)
        return False

    print("✅ DATA VALIDATION PASSED!")

    return True


if __name__ == "__main__":

    file_path = "data/sales.csv"

    result = validate_data(file_path)

    print("\nValidation result:", result)