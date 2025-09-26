
import pytest
from unittest.mock import MagicMock

from pydantic_ai import RunContext

from insight_bot.core.agent import InsightAgentDeps
from insight_bot.tools.analysis_planner import create_analysis_plan


@pytest.fixture
def mock_deps():
    """Provides a mock InsightAgentDeps instance."""
    deps = InsightAgentDeps()
    deps.active_survey = "test_survey"
    
    deps._get_survey_metadata = MagicMock(return_value={
        "test_survey": {
            "survey_name": "test_survey",
            "column_mapping": {"col1": "question1"}
        },
        "no_mapping_survey": {
            "survey_name": "no_mapping_survey"
        }
    })
    return deps


@pytest.fixture
def mock_ctx(mock_deps):
    """Provides a mock RunContext instance."""
    return RunContext(deps=mock_deps, model=MagicMock(), usage=MagicMock())


def test_create_analysis_plan_no_active_survey(mock_ctx):
    """Tests that an error is returned when no survey is active."""
    mock_ctx.deps.active_survey = None
    result = create_analysis_plan(mock_ctx, user_query="test query")
    assert "Error: No active survey" in result


def test_create_analysis_plan_no_column_mapping(mock_ctx):
    """Tests that an error is returned when the active survey has no column mapping."""
    mock_ctx.deps.active_survey = "no_mapping_survey"
    result = create_analysis_plan(mock_ctx, user_query="test query")
    assert "Error: No column mapping found" in result


def test_create_analysis_plan_success(mock_ctx, monkeypatch):
    """Tests the successful generation of an analysis plan."""
    mock_plan = "1. Analyze col1" 
    mock_response = MagicMock()
    mock_response.output = mock_plan
    
    # Mock the planner_agent's run_sync method
    mock_run_sync = MagicMock(return_value=mock_response)
    monkeypatch.setattr("insight_bot.tools.analysis_planner.planner_agent.run_sync", mock_run_sync)
    
    result = create_analysis_plan(mock_ctx, user_query="test query")
    
    # Assert that the agent was called with a prompt that contains the user query and column mapping
    mock_run_sync.assert_called_once()
    call_args = mock_run_sync.call_args[0][0]
    assert "test query" in call_args
    assert "- `col1`: question1" in call_args
    
    # Assert that the deps and the result are updated correctly
    assert mock_ctx.deps.analysis_plan == mock_plan
    assert "Successfully generated insight ideas" in result
    assert mock_plan in result
