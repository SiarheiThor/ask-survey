
import json
import os
import tempfile
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock

from pydantic_ai import RunContext

from insight_bot.core.agent import InsightAgentDeps
from insight_bot.tools.survey_finder import set_active_survey


def test_set_active_survey():
    with tempfile.TemporaryDirectory() as tmpdir:
        processed_data_path = Path(tmpdir)
        survey_name = "test_survey"
        survey_file_path = processed_data_path / f"{survey_name}.csv"
        metadata_file_path = processed_data_path / f"{survey_name}_metadata.json"

        # Create dummy survey CSV
        pd.DataFrame({"question1": ["answer1"]}).to_csv(survey_file_path, index=False)

        # Create dummy metadata JSON
        metadata = {
            "survey_name": survey_name,
            "link_to_survey": str(survey_file_path),
        }
        with open(metadata_file_path, "w") as f:
            json.dump(metadata, f)

        # Create mock dependencies
        deps = InsightAgentDeps(processed_data_path=processed_data_path)
        ctx = RunContext(deps=deps, model=MagicMock(), usage=MagicMock())

        # Test setting a valid survey
        result = set_active_survey(ctx, survey_name)
        assert deps.active_survey == survey_name
        assert result == f"'{survey_name}' is now the active survey. You can proceed with querying it."

        # Test setting an invalid survey
        invalid_survey_name = "non_existent_survey"
        result = set_active_survey(ctx, invalid_survey_name)
        assert deps.active_survey == survey_name  # Should not have changed
        assert result == f"Error: Survey '{invalid_survey_name}' not found. Please choose from the list of available surveys."
