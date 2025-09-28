import itertools
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
from pydantic_ai import RunContext
from insight_bot.core.segmentation_analyst_agent import segmentation_analyst_agent, SegmentationAgentDeps
from insight_bot.core.classifier_agent import classify_columns
import argparse

def convert_tuple_keys_to_string(d):
    if not isinstance(d, dict):
        return d
    return {str(k): convert_tuple_keys_to_string(v) for k, v in d.items()}

def calculate_contingency_statistics(contingency_table, column_mapping, seg_cols, content_col):
    """
    Calculate simplified statistics for contingency table with structured output.
    Returns counts and relative percentages in question/answer/freq format.
    """
    # Convert to numpy array for calculations
    observed = contingency_table.values
    total_n = observed.sum()
    
    # Calculate relative percentages (within each segment)
    relative_percentages = (observed / observed.sum(axis=1, keepdims=True) * 100).round(2)
    
    # Create structured format with question/answer/freq
    def create_structured_format(array, contingency_table, column_mapping, seg_cols, content_col, is_percentage=False):
        result = []
        
        # Get question texts
        content_question = column_mapping.get(content_col, content_col)
        
        for i, row_index in enumerate(contingency_table.index):
            # Handle both single and double segmentation
            if isinstance(row_index, tuple):
                # Double segmentation: (seg1_value, seg2_value)
                seg1_val, seg2_val = row_index
                seg1_question = column_mapping.get(seg_cols[0], seg_cols[0])
                seg2_question = column_mapping.get(seg_cols[1], seg_cols[1])
                segment_description = f"{seg1_question}: {seg1_val} & {seg2_question}: {seg2_val}"
            else:
                # Single segmentation
                seg_question = column_mapping.get(seg_cols[0], seg_cols[0])
                segment_description = f"{seg_question}: {row_index}"
            
            for j, col_name in enumerate(contingency_table.columns):
                entry = {
                    "question": content_question,
                    "answer": str(col_name),
                    "segment": segment_description,
                    "freq" if not is_percentage else "percentage": float(array[i, j])
                }
                result.append(entry)
        
        return result
    
    return {
        "counts": create_structured_format(observed, contingency_table, column_mapping, seg_cols, content_col),
        "relative_percentages": create_structured_format(relative_percentages, contingency_table, column_mapping, seg_cols, content_col, is_percentage=True),
        "total_sample_size": int(total_n)
    }

def validate_statistical_requirements(contingency_table, min_expected_freq=5, min_cell_count=5):
    """
    Simplified validation for statistical requirements.
    Returns key warnings and identifies problematic cells in structured format.
    """
    warnings = []
    
    # Check expected frequencies
    chi2, p_value, dof, expected = chi2_contingency(contingency_table.values)
    observed = contingency_table.values
    
    # Identify cells with low expected frequencies
    low_expected_cells = []
    for i, row_name in enumerate(contingency_table.index):
        for j, col_name in enumerate(contingency_table.columns):
            if expected[i, j] < min_expected_freq:
                cell_info = {
                    "segment": str(row_name) if not isinstance(row_name, tuple) else f"{row_name[0]}_{row_name[1]}",
                    "answer": str(col_name),
                    "expected_frequency": round(expected[i, j], 2),
                    "observed_count": int(observed[i, j])
                }
                low_expected_cells.append(cell_info)
    
    # Identify cells with very low expected frequencies (< 1)
    very_low_expected_cells = []
    for i, row_name in enumerate(contingency_table.index):
        for j, col_name in enumerate(contingency_table.columns):
            if expected[i, j] < 1:
                cell_info = {
                    "segment": str(row_name) if not isinstance(row_name, tuple) else f"{row_name[0]}_{row_name[1]}",
                    "answer": str(col_name),
                    "expected_frequency": round(expected[i, j], 2),
                    "observed_count": int(observed[i, j])
                }
                very_low_expected_cells.append(cell_info)
    
    # Identify cells with small observed counts
    small_count_cells = []
    for i, row_name in enumerate(contingency_table.index):
        for j, col_name in enumerate(contingency_table.columns):
            if observed[i, j] < min_cell_count:
                cell_info = {
                    "segment": str(row_name) if not isinstance(row_name, tuple) else f"{row_name[0]}_{row_name[1]}",
                    "answer": str(col_name),
                    "observed_count": int(observed[i, j])
                }
                small_count_cells.append(cell_info)
    
    # Create warnings
    if low_expected_cells:
        pct_low_expected = (len(low_expected_cells) / expected.size) * 100
        warnings.append(f"{pct_low_expected:.1f}% of cells have expected frequency < {min_expected_freq}")
    
    if very_low_expected_cells:
        warnings.append(f"{len(very_low_expected_cells)} cells have expected frequency < 1")
    
    if small_count_cells:
        warnings.append(f"{len(small_count_cells)} cells have observed count < {min_cell_count}")
    
    total_n = observed.sum()
    if total_n < 20:
        warnings.append(f"Small sample size (n={total_n})")
    
    return {
        "is_statistically_reliable": len(warnings) == 0,
        "warnings": warnings,
        "problematic_cells": {
            "low_expected_frequency": low_expected_cells,
            "very_low_expected_frequency": very_low_expected_cells,
            "low_observed_count": small_count_cells
        },
        "total_sample_size": int(total_n)
    }

def interpret_association_strength(chi2, dof, n):
    """
    Calculate and interpret effect size using Cramér's V.
    """
    cramers_v = np.sqrt(chi2 / (n * (min(dof + 1, n) - 1)))
    
    # Cohen's guidelines for Cramér's V
    if cramers_v < 0.1:
        strength = "negligible"
    elif cramers_v < 0.3:
        strength = "small"
    elif cramers_v < 0.5:
        strength = "medium"
    else:
        strength = "large"
    
    return {
        "cramers_v": round(cramers_v, 3),
        "effect_size": strength,
        "interpretation": f"The association has a {strength} effect size (Cramér's V = {cramers_v:.3f})"
    }

@segmentation_analyst_agent.tool
def run_segmentation_analysis(
    ctx: RunContext[SegmentationAgentDeps],
    survey_name: str,
    output_path: str,
    segmentation_columns: list[str] | None = None,
    content_columns: list[str] | None = None,
    min_expected_freq: float = 5.0,
    min_cell_count: int = 5
) -> str:
    """
    Performs single and double segmentation analysis on survey data and saves the results to a file.
    
    If segmentation_columns and content_columns are not provided, they will be classified using the classifier agent.
    Results are stored in structured format with question/answer/freq entries.
    """
    print("--- Starting segmentation analysis tool ---")
    ctx.deps.active_survey = survey_name
    all_metadata = ctx.deps._get_survey_metadata()
    survey_metadata = all_metadata.get(survey_name)

    if not survey_metadata:
        raise FileNotFoundError(f"Metadata for survey '{survey_name}' not found.")

    column_mapping = survey_metadata.get("column_mapping", {})
    data_types = survey_metadata.get("data_types", {})
    
    if segmentation_columns is None or content_columns is None:
        # Use the classifier agent to identify question types
        print("--- Classifying columns using LLM agent ---")
        classified_columns = classify_columns(column_mapping)
        segmentation_columns = classified_columns.segmentation_columns
        content_columns = classified_columns.content_columns
        print("--- Finished classifying columns ---")
    else:
        print("--- Using provided column classifications ---")
    
    df = ctx.deps.get_survey_df(survey_name)
    significant_analyses = {}
    
    print("--- Starting single segmentation analysis ---")
    for i, (seg, content) in enumerate(itertools.product(segmentation_columns, content_columns)):
        print(f"Analyzing combination {i+1}: {seg} vs {content}")
        if seg not in df.columns or content not in df.columns:
            continue

        if data_types.get(content) == "Text":
            print(f"Skipping combination {i+1} because '{content}' is a Text column.")
            continue
        
        summary_key = f"Relationship between {column_mapping.get(seg, seg)} and {column_mapping.get(content, content)}"
        try:
            contingency = pd.crosstab(df[seg], df[content])
            chi2, p, dof, expected = chi2_contingency(contingency)
            
            # Validate statistical requirements
            validation = validate_statistical_requirements(
                contingency, min_expected_freq, min_cell_count
            )
            
            # Calculate structured statistics
            contingency_stats = calculate_contingency_statistics(
                contingency, column_mapping, [seg], content
            )
            
            # Calculate effect size
            effect_size = interpret_association_strength(chi2, dof, contingency_stats["total_sample_size"])
            
            if p < 0.05:
                print(f"  -> Found significant result (p={p:.4f}, Cramér's V={effect_size['cramers_v']:.3f}). Adding to report.")
                
                analysis_result = {
                    "summary_key": summary_key,
                    "type": "single_segmentation",
                    "statistical_tests": {
                        "chi_square": round(chi2, 4),
                        "p_value": round(p, 6),
                        "degrees_of_freedom": int(dof),
                        "significant": True
                    },
                    "effect_size": effect_size,
                    "interpretation": f"There is a significant association between {seg} and {content}. {effect_size['interpretation']}",
                    "contingency_analysis": contingency_stats,
                    "statistical_validation": validation
                }
                
                # Add warnings to interpretation if present
                if validation["warnings"]:
                    analysis_result["interpretation"] += f" Note: {'; '.join(validation['warnings'])}"
                
                significant_analyses[f"{seg}__{content}"] = analysis_result
            else:
                print(f"  -> Result not significant (p={p:.4f}). Skipping.")

        except Exception as e:
            print(f"Could not analyze {seg} and {content}: {e}")

    print("--- Starting double segmentation analysis ---")
    for i, ((seg1, seg2), content) in enumerate(itertools.product(itertools.combinations(segmentation_columns, 2), content_columns)):
        print(f"Analyzing combination {i+1}: {seg1} & {seg2} vs {content}")
        if seg1 not in df.columns or seg2 not in df.columns or content not in df.columns:
            continue

        if data_types.get(content) == "Text":
            print(f"Skipping combination {i+1} because '{content}' is a Text column.")
            continue

        summary_key = f"Relationship between {column_mapping.get(seg1, seg1)}, {column_mapping.get(seg2, seg2)}, and {column_mapping.get(content, content)}"
        try:
            contingency = pd.crosstab([df[seg1], df[seg2]], df[content])
            chi2, p, dof, expected = chi2_contingency(contingency)

            # Validate statistical requirements
            validation = validate_statistical_requirements(
                contingency, min_expected_freq, min_cell_count
            )
            
            # Calculate structured statistics
            contingency_stats = calculate_contingency_statistics(
                contingency, column_mapping, [seg1, seg2], content
            )
            
            # Calculate effect size
            effect_size = interpret_association_strength(chi2, dof, contingency_stats["total_sample_size"])

            if p < 0.05:
                print(f"  -> Found significant result (p={p:.4f}, Cramér's V={effect_size['cramers_v']:.3f}). Adding to report.")

                analysis_result = {
                    "summary_key": summary_key,
                    "type": "double_segmentation",
                    "statistical_tests": {
                        "chi_square": round(chi2, 4),
                        "p_value": round(p, 6),
                        "degrees_of_freedom": int(dof),
                        "significant": True
                    },
                    "effect_size": effect_size,
                    "interpretation": f"There is a significant association between {seg1}, {seg2}, and {content}. {effect_size['interpretation']}",
                    "contingency_analysis": contingency_stats,
                    "statistical_validation": validation
                }
                
                # Add warnings to interpretation if present
                if validation["warnings"]:
                    analysis_result["interpretation"] += f" Note: {'; '.join(validation['warnings'])}"

                significant_analyses[f"{seg1}_{seg2}__{content}"] = analysis_result
            else:
                print(f"  -> Result not significant (p={p:.4f}). Skipping.")

        except Exception as e:
            print(f"Could not analyze {seg1}, {seg2} and {content}: {e}")

    print("--- Finished statistical analysis ---")
    
    results_to_save = {
        "metadata": {
            "dataset": survey_metadata.get('link_to_survey'),
            "segmentation_columns": segmentation_columns,
            "content_columns": content_columns,
            "statistical_parameters": {
                "min_expected_frequency": min_expected_freq,
                "min_cell_count": min_cell_count,
                "significance_level": 0.05
            }
        },
        "analyses": significant_analyses
    }

    print(f"--- Saving analysis to {output_path} ---")
    with open(output_path, 'w') as f:
        json.dump(results_to_save, f, indent=4)

    return f"Segmentation analysis completed and saved to {output_path}. Found {len(significant_analyses)} significant associations."

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run segmentation analysis in isolation.")
    parser.add_argument("survey_name", help="Name of the survey to analyze.")
    parser.add_argument("output_path", help="Path to save the analysis results (JSON file).")
    parser.add_argument("--segmentation_columns", nargs="*", help="List of segmentation column names (optional, will classify if not provided).")
    parser.add_argument("--content_columns", nargs="*", help="List of content column names (optional, will classify if not provided).")
    args = parser.parse_args()

    # Set up dependencies (assuming run from project root)
    deps = SegmentationAgentDeps(processed_data_path=Path("data/processed"))

    # Create a mock RunContext
    from unittest.mock import MagicMock
    ctx = RunContext(deps=deps, model=MagicMock(), usage=MagicMock())

    # Call the function
    result = run_segmentation_analysis(
        ctx,
        survey_name=args.survey_name,
        output_path=args.output_path,
        segmentation_columns=args.segmentation_columns,
        content_columns=args.content_columns,
    )
    print(result)