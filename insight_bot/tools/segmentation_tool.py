import itertools
import json
from pathlib import Path
import pandas as pd
from scipy.stats import chi2_contingency
from pydantic_ai import RunContext
from insight_bot.core.segmentation_analyst_agent import segmentation_analyst_agent, SegmentationAgentDeps
from insight_bot.core.classifier_agent import classify_columns

def convert_tuple_keys_to_string(d):
    if not isinstance(d, dict):
        return d
    return {str(k): convert_tuple_keys_to_string(v) for k, v in d.items()}

@segmentation_analyst_agent.tool
def run_segmentation_analysis(
    ctx: RunContext[SegmentationAgentDeps],
    survey_name: str,
    output_path: str,
) -> str:
    """
    Performs single and double segmentation analysis on survey data and saves the results to a file.
    """
    print("--- Starting segmentation analysis tool ---")
    ctx.deps.active_survey = survey_name
    all_metadata = ctx.deps._get_survey_metadata()
    survey_metadata = all_metadata.get(survey_name)

    if not survey_metadata:
        raise FileNotFoundError(f"Metadata for survey '{survey_name}' not found.")

    column_mapping = survey_metadata.get("column_mapping", {})
    data_types = survey_metadata.get("data_types", {})
    
    # Use the classifier agent to identify question types
    print("--- Classifying columns using LLM agent ---")
    classified_columns = classify_columns(column_mapping)
    segmentation_columns = classified_columns.segmentation_columns
    content_columns = classified_columns.content_columns
    print("--- Finished classifying columns ---")
    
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
            chi2, p, _, _ = chi2_contingency(contingency)
            
            if p < 0.05:
                print(f"  -> Found significant result (p={p:.4f}). Adding to report.")
                significant_analyses[f"{seg}__{content}"] = {
                    "summary_key": summary_key,
                    "type": "single_segmentation",
                    "chi_square": chi2,
                    "p_value": p,
                    "significant": True,
                    "interpretation": f"There is a significant association between {seg} and {content}.",
                    "contingency_table": contingency.to_dict()
                }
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
            chi2, p, _, _ = chi2_contingency(contingency)

            if p < 0.05:
                print(f"  -> Found significant result (p={p:.4f}). Adding to report.")
                contingency_dict = contingency.to_dict()
                contingency_table = convert_tuple_keys_to_string(contingency_dict)

                significant_analyses[f"{seg1}_{seg2}__{content}"] = {
                    "summary_key": summary_key,
                    "type": "double_segmentation",
                    "chi_square": chi2,
                    "p_value": p,
                    "significant": True,
                    "interpretation": f"There is a significant association between {seg1}, {seg2}, and {content}.",
                    "contingency_table": contingency_table
                }
            else:
                print(f"  -> Result not significant (p={p:.4f}). Skipping.")

        except Exception as e:
            print(f"Could not analyze {seg1}, {seg2} and {content}: {e}")

    print("--- Finished statistical analysis ---")
    
    results_to_save = {
        "metadata": {
            "dataset": survey_metadata.get('link_to_survey'),
            "segmentation_columns": segmentation_columns,
            "content_columns": content_columns
        },
        "analyses": significant_analyses
    }

    print(f"--- Saving analysis to {output_path} ---")
    with open(output_path, 'w') as f:
        json.dump(results_to_save, f, indent=4)

    return f"Segmentation analysis completed and saved to {output_path}"