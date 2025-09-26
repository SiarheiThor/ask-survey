import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def infer_data_type(series: pd.Series) -> str:
    """Infer data type for a pandas Series."""
    if pd.api.types.is_numeric_dtype(series):
        return "Numerical"
    elif pd.api.types.is_categorical_dtype(series) or series.nunique() / len(series) < 0.1:
        return "Categorical"
    else:
        return "Text"


def bucket_age(age: float) -> str:
    """Buckets age into predefined categories."""
    if pd.isna(age):
        return "Not specified"
    age = int(age)

    if age < 18:
        return "Under 18"
    elif 18 <= age <= 24:
        return "18-24"
    elif 25 <= age <= 34:
        return "25-34"
    elif 35 <= age <= 44:
        return "35-44"
    elif 45 <= age <= 54:
        return "45-54"
    elif 55 <= age <= 64:
        return "55-64"
    elif 65 <= age <= 75:
        return "65-75"
    else:  # age > 75
        return "Over 75"


def create_metadata(
    csv_path: Path,
    description: str,
    output_dir: Path,
    demographic_cols: List[str] = None,
):
    """
    Generates a metadata.json file for a given survey CSV.

    Args:
        csv_path: Path to the survey CSV file.
        description: A high-level description of the survey's purpose.
        output_dir: The directory to save the metadata.json file.
        demographic_cols: A list of columns to be treated as demographic data.
    """
    if demographic_cols is None:
        demographic_cols = ["Age", "Gender", "Country"]

    df = pd.read_csv(csv_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata: Dict[str, Any] = {
        "survey_name": None, # get the survey name from the csv file name
        "date_conducted": None, # get the date conducted from the timestamp column
        "survey_summary": description,
        "column_mapping": {col: col for col in df.columns},
        "data_types": {col: infer_data_type(df[col]) for col in df.columns},
        "demographics_profile": {},
    }

    for col in demographic_cols:
        if col in df.columns:
            if col == "Age":
                series_to_profile = pd.to_numeric(df[col], errors="coerce").apply(
                    bucket_age
                )
            else:
                series_to_profile = df[col]

            counts = series_to_profile.value_counts()
            percentages = series_to_profile.value_counts(normalize=True)
            profile_data = {}
            for value, count in counts.items():
                percentage = percentages[value]
                profile_data[str(value)] = {
                    "count": int(count),
                    "percentage": f"{percentage:.2%}",
                }
            metadata["demographics_profile"][col] = profile_data

    metadata_path = output_dir / f"{csv_path.stem}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    # Example Usage
    project_root = Path(__file__).parent.parent.parent
    raw_data_path = project_root / "data" / "Mental_Health_Tech.csv"
    processed_data_path = project_root / "data" / "processed"
    description_path = project_root / "data" / "description.txt"

    with open(description_path) as f:
        survey_description = f.read()

    create_metadata(
        csv_path=raw_data_path,
        description=survey_description,
        output_dir=processed_data_path,
        demographic_cols=["Age", "Gender", "Country"],
    )
