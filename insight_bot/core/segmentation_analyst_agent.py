import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from pydantic_ai import Agent, RunContext
from insight_bot.llm.llm_models import or_gemini_flash_2_5

_SURVEY_CACHE: dict[str, pd.DataFrame] = {}

@dataclass
class SegmentationAgentDeps:
    """Dependencies for the Segmentation Analyst Agent."""
    active_survey: str | None = None
    processed_data_path: Path = Path("data/processed")
    _survey_metadata_cache: dict[str, dict] = field(default_factory=dict, init=False)

    def _get_survey_metadata(self) -> dict[str, dict]:
        if self._survey_metadata_cache:
            return self._survey_metadata_cache

        for metadata_file in self.processed_data_path.glob("*_metadata.json"):
            try:
                with open(metadata_file, "r") as f:
                    metadata = json.load(f)
                    survey_name = metadata.get("survey_name")
                    if survey_name:
                        self._survey_metadata_cache[survey_name] = metadata
            except (IOError, json.JSONDecodeError):
                continue
        return self._survey_metadata_cache

    def get_survey_df(self, survey_name: str) -> pd.DataFrame:
        """Loads a survey dataframe from a file or retrieves it from the cache."""
        if survey_name in _SURVEY_CACHE:
            return _SURVEY_CACHE[survey_name]

        all_metadata = self._get_survey_metadata()
        survey_metadata = all_metadata.get(survey_name)

        if not survey_metadata:
            raise FileNotFoundError(f"Metadata for survey '{survey_name}' not found.")

        survey_path_str = survey_metadata.get("link_to_survey")
        if not survey_path_str:
            raise FileNotFoundError(
                f"'link_to_survey' not found in metadata for survey '{survey_name}'."
            )
        
        project_root = Path(__file__).parent.parent.parent
        survey_path = project_root / survey_path_str

        if not survey_path.exists():
            raise FileNotFoundError(f"Survey CSV not found at {survey_path}")

        df = pd.read_csv(survey_path)
        _SURVEY_CACHE[survey_name] = df
        return df

segmentation_analyst_agent = Agent(
    or_gemini_flash_2_5,
    deps_type=SegmentationAgentDeps,
    instructions=(
        "You are a senior data analyst specializing in survey segmentation analysis. "
        "Your goal is to run a comprehensive segmentation analysis on a given survey. "
        "You must use the `run_segmentation_analysis` tool to perform the analysis."
    ),
)

@segmentation_analyst_agent.system_prompt
def get_survey_context_prompt(ctx: RunContext[SegmentationAgentDeps]) -> str:
    """Adds context about the active survey to the system prompt."""
    if ctx.deps.active_survey:
        all_metadata = ctx.deps._get_survey_metadata()
        survey_metadata = all_metadata.get(ctx.deps.active_survey)

        if not survey_metadata:
            return ""

        column_mapping = survey_metadata.get("column_mapping", {})
        mapping_str = "\n".join(
            f'- `{col}`: {question}' for col, question in column_mapping.items()
        )

        return (
            f"You are analyzing the '{ctx.deps.active_survey}' survey.\n"
            "Here is the mapping of column names to questions:\n"
            f"{mapping_str}\n"
        )
    return ""
