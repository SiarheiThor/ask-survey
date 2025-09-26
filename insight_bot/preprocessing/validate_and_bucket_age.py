import pandas as pd
from pathlib import Path

def validate_and_bucket_age(input_path: str, output_path: str):
    """
    Loads survey data, validates the 'Age' column, and adds a new 'Age_Group' column with bucketed ages.
    """
    print(f"--- Loading data from {input_path} ---")
    df = pd.read_csv(input_path)

    print("--- Validating 'Age' column ---")
    # Convert 'Age' to numeric, coercing errors to NaN
    original_ages = df['Age'].copy()
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')

    # Identify invalid age entries
    invalid_mask = df['Age'].isna() | (df['Age'] < 10) | (df['Age'] > 100)
    invalid_ages = original_ages[invalid_mask]
    if not invalid_ages.empty:
        print(f"Found and removed {len(invalid_ages)} invalid age entries:")
        for index, age in invalid_ages.items():
            print(f"  - Row {index}: '{age}'")
    
    # Remove rows with invalid ages
    df = df[~invalid_mask].copy() # Use .copy() to avoid SettingWithCopyWarning

    print("--- Bucketing ages into groups ---")
    # Define age buckets
    bins = [0, 17, 24, 34, 44, 54, 64, 100]
    labels = ['Under 18', '18-24', '25-34', '35-44', '45-54', '55-64', '65+']
    
    # Create the 'Age_Group' column
    df.loc[:, 'Age_Group'] = pd.cut(df['Age'], bins=bins, labels=labels, right=True)

    # Drop the original 'Age' column
    df.drop(columns=['Age'], inplace=True)

    print(f"--- Saving processed data to {output_path} ---")
    # Ensure the output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("--- Age validation and bucketing complete ---")
    print(f"\nValue counts for new 'Age_Group' column:")
    print(df['Age_Group'].value_counts().sort_index())

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    raw_data_path = project_root / "data" / "Mental_Health_Tech.csv"
    processed_data_path = project_root / "data" / "processed" / "Mental_Health_Tech_processed.csv"

    validate_and_bucket_age(str(raw_data_path), str(processed_data_path))
