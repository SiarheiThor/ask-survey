import argparse
import json
from pathlib import Path
import pandas as pd
from typing import Any, Dict, List

# Assuming the following files are refactored to have callable functions
from insight_bot.preprocessing.validate_and_bucket_age import process_age
from insight_bot.preprocessing.format_country_column import format_country
from insight_bot.preprocessing.generate_segmentation_analysis import generate_analysis
from insight_bot.preprocessing.generate_vector_store import generate_vector_store

def infer_data_type(series: pd.Series) -> str:
    """Infer data type for a pandas Series."""
    if pd.api.types.is_numeric_dtype(series):
        return "Numerical"
    elif pd.api.types.is_categorical_dtype(series) or series.nunique() / len(series) < 0.1:
        return "Categorical"
    else:
        return "Text"

def create_metadata(
    df: pd.DataFrame,
    survey_name: str,
    description: str,
    output_dir: Path,
    demographic_cols: List[str] = None,
) -> Path:
    """
    Generates a metadata.json file for a given survey DataFrame.
    """
    if demographic_cols is None:
        demographic_cols = ["Age", "Gender", "Country"]

    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Use the DataFrame directly
    metadata: Dict[str, Any] = {
        "survey_name": survey_name,
        "date_conducted": None,  # Placeholder
        "survey_summary": description,
        "column_mapping": {col: col for col in df.columns},
        "data_types": {col: infer_data_type(df[col]) for col in df.columns},
        "demographics_profile": {},
    }

    for col in demographic_cols:
        if col in df.columns:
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

    metadata_path = output_dir / f"{survey_name}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    
    print(f"Metadata saved to {metadata_path}")
    return metadata_path

def run_pipeline(csv_path: Path, description: str, processed_data_path: Path):
    """
    Runs the full preprocessing pipeline for a survey.
    """
    survey_name = csv_path.stem
    
    # 1. Read and Standardize Data
    print("Step 1: Standardizing data...")
    df = pd.read_csv(csv_path)
    df = process_age(df)
    df = format_country(df)
    # Save the processed dataframe
    processed_csv_path = processed_data_path / f"{survey_name}_processed.csv"
    df.to_csv(processed_csv_path, index=False)
    print(f"Standardized data saved to {processed_csv_path}")

    # 2. Generate Metadata
    print("\nStep 2: Generating metadata...")
    create_metadata(
        df=df,
        survey_name=survey_name,
        description=description,
        output_dir=processed_data_path,
    )

    # 3. Generate Segmentation Analysis
    print("\nStep 3: Generating segmentation analysis...")
    segmentation_analysis_path = processed_data_path / f"{survey_name}_segmentation_analysis.json"
    generate_analysis(processed_csv_path, segmentation_analysis_path)

    # 4. Generate Vector Embeddings
    print("\nStep 4: Generating vector embeddings...")
    vector_store_path = processed_data_path / f"{survey_name}_vector_store.json"
    generate_vector_store(segmentation_analysis_path, vector_store_path)
    
    print("\nPreprocessing pipeline finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full preprocessing pipeline for a survey.")
    parser.add_argument("csv_path", type=Path, help="Path to the raw survey CSV file.")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent
    processed_data_path = project_root / "data" / "processed"
    description_path = project_root / "data" / "description.txt" # Assuming a generic description for now

    with open(description_path) as f:
        survey_description = f.read()

    run_pipeline(args.csv_path, survey_description, processed_data_path)
