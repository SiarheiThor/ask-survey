import pandas as pd
from pathlib import Path

def format_country_column(input_path: str, output_path: str):
    """
    Loads survey data, consolidates the 'Country' column, and removes the original 'Country' and 'state' columns.
    """
    print(f"--- Loading data from {input_path} ---")
    df = pd.read_csv(input_path)

    def group_country(country):
        if country == 'United States':
            return 'US'
        if country == 'United Kingdom':
            return 'UK'
        return 'Else'

    print("--- Formatting 'Country' column ---")
    df['Country_Group'] = df['Country'].apply(group_country)

    print("--- Removing old columns ---")
    df.drop(columns=['Country', 'state'], inplace=True)

    print(f"--- Saving formatted data to {output_path} ---")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("--- Country formatting complete ---")
    print(f"\nValue counts for new 'Country_Group' column:")
    print(df['Country_Group'].value_counts())

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    raw_data_path = project_root / "data" / "Mental_Health_Tech.csv"
    formatted_data_path = project_root / "data" / "Mental_Health_Tech_formatted.csv"

    format_country_column(str(raw_data_path), str(formatted_data_path))
