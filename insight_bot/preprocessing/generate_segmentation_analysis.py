import json
from pathlib import Path
from insight_bot.core.segmentation_analyst_agent import segmentation_analyst_agent, SegmentationAgentDeps
from insight_bot.tools import segmentation_tool # Import the tool to register it

if __name__ == "__main__":
    print("--- Starting segmentation analysis script ---")
    project_root = Path(__file__).parent.parent.parent
    output_path = project_root / "data" / "processed" / "segmentation_analysis.json"
    survey_name = "Mental_Health_Tech"  # Updated to match the metadata filename format

    deps = SegmentationAgentDeps()
    
    # The tool is automatically registered when the module is imported
    _ = segmentation_tool

    print(f"--- Running segmentation analyst agent for survey: {survey_name} ---")
    result = segmentation_analyst_agent.run_sync(
        user_prompt=f"Run the segmentation analysis for the '{survey_name}' survey and save the results to '{output_path}'.",
        deps=deps,
    )
    print("--- Segmentation analyst agent finished ---")

    print(result.output)
