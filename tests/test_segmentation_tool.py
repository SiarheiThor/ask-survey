
import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from unittest.mock import MagicMock

from pydantic_ai import RunContext

from insight_bot.core.classifier_agent import ClassifiedColumns
from insight_bot.core.segmentation_analyst_agent import SegmentationAgentDeps
from insight_bot.tools.segmentation_tool import run_segmentation_analysis


@pytest.fixture
def temp_dir():
    """Provides a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_deps(temp_dir):
    """Provides a mock SegmentationAgentDeps instance."""
    return SegmentationAgentDeps(processed_data_path=temp_dir)


@pytest.fixture
def mock_ctx(mock_deps):
    """Provides a mock RunContext instance."""
    return RunContext(deps=mock_deps, model=MagicMock(), usage=MagicMock())


def test_run_segmentation_analysis(mock_ctx, mock_deps, temp_dir, monkeypatch):
    """Tests the full run_segmentation_analysis tool."""
    # 1. Setup: Create dummy data and metadata
    survey_name = "test_survey"
    survey_df = pd.DataFrame({
        "seg1": ["A"] * 20 + ["B"] * 20,
        "cont1": ["X"] * 15 + ["Y"] * 5 + ["X"] * 5 + ["Y"] * 15, # Significant relationship
        "text_col": ["some text"] * 40
    })
    
    survey_csv_path = temp_dir / f"{survey_name}.csv"
    survey_df.to_csv(survey_csv_path, index=False)

    metadata = {
        "survey_name": survey_name,
        "link_to_survey": str(survey_csv_path),
        "column_mapping": {"seg1": "Segment 1", "cont1": "Content 1", "text_col": "Free Text"},
        "data_types": {"seg1": "Categorical", "cont1": "Categorical", "text_col": "Text"}
    }
    metadata_path = temp_dir / f"{survey_name}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)

    # 2. Mock external calls
    mock_classified_columns = ClassifiedColumns(
        segmentation_columns=["seg1"],
        content_columns=["cont1", "text_col"]
    )
    monkeypatch.setattr(
        "insight_bot.tools.segmentation_tool.classify_columns",
        MagicMock(return_value=mock_classified_columns)
    )

    # 3. Run the tool
    output_json_path = temp_dir / "analysis.json"
    result_msg = run_segmentation_analysis(
        mock_ctx, 
        survey_name=survey_name, 
        output_path=str(output_json_path)
    )

    # 4. Assertions
    assert f"Segmentation analysis completed and saved to {output_json_path}" in result_msg
    assert output_json_path.exists()

    with open(output_json_path, "r") as f:
        analysis_results = json.load(f)

    # Check metadata in results
    assert analysis_results["metadata"]["dataset"] == str(survey_csv_path)
    assert analysis_results["metadata"]["segmentation_columns"] == ["seg1"]
    assert analysis_results["metadata"]["content_columns"] == ["cont1", "text_col"]

    # Check that only the significant analysis was saved
    assert len(analysis_results["analyses"]) == 1
    assert "seg1__cont1" in analysis_results["analyses"]
    
    # Check details of the significant analysis
    seg1_cont1_analysis = analysis_results["analyses"]["seg1__cont1"]
    assert seg1_cont1_analysis["significant"] is True
    assert seg1_cont1_analysis["p_value"] < 0.05
    assert "contingency_table" in seg1_cont1_analysis
    assert seg1_cont1_analysis["contingency_table"]["X"]["A"] == 15
