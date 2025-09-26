
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from pydantic_ai import RunContext, ModelRetry

from insight_bot.core.agent import InsightAgentDeps
from insight_bot.tools.data_query import get_demographics_profile, run_data_query, MIN_SAMPLE_SIZE


@pytest.fixture
def mock_deps():
    """Provides a mock InsightAgentDeps instance."""
    deps = InsightAgentDeps()
    deps.active_survey = "test_survey"
    
    # Mock the _get_survey_metadata method to return some dummy data
    deps._get_survey_metadata = MagicMock(return_value={
        "test_survey": {
            "survey_name": "test_survey",
            "demographics_profile": {"Age": {"mean": 30}},
            "link_to_survey": "dummy_path.csv"
        }
    })
    
    # Mock get_survey_df to return a dummy dataframe
    dummy_df = pd.DataFrame({
        'Age': range(20, 20 + MIN_SAMPLE_SIZE * 2),
        'Country': ['USA'] * MIN_SAMPLE_SIZE * 2
    })
    deps.get_survey_df = MagicMock(return_value=dummy_df)
    
    return deps


@pytest.fixture
def mock_ctx(mock_deps):
    """Provides a mock RunContext instance."""
    return RunContext(deps=mock_deps, model=MagicMock(), usage=MagicMock())


def test_get_demographics_profile_success(mock_ctx):
    """Tests successful retrieval of a demographics profile."""
    profile = get_demographics_profile(mock_ctx, survey_name="test_survey")
    assert profile == {"Age": {"mean": 30}}


def test_get_demographics_profile_no_active_survey(mock_ctx):
    """Tests the case where no active survey is set."""
    mock_ctx.deps.active_survey = None
    result = get_demographics_profile(mock_ctx, survey_name="test_survey")
    assert "Error: No active survey" in result


def test_run_data_query_success(mock_ctx):
    """Tests a successful run_data_query call."""
    query = "SELECT * FROM survey_df"
    result = run_data_query(mock_ctx, survey_name="test_survey", sql_query=query)

    assert "Executed SQL. Result is stored as `Out[1]`" in result
    assert "Preview:" in result
    assert "Out[1]" in mock_ctx.deps.query_output
    assert isinstance(mock_ctx.deps.query_output["Out[1]"], pd.DataFrame)


def test_run_data_query_small_sample_size(mock_ctx):
    """Tests the statistical significance check."""
    query = f"SELECT * FROM survey_df WHERE Age < 25"
    result = run_data_query(mock_ctx, survey_name="test_survey", sql_query=query)
    
    assert "Warning: The data subset for your query is too small" in result
    assert "Analysis cannot proceed" in result


def test_run_data_query_invalid_query_type(mock_ctx):
    """Tests the guardrail against non-SELECT queries."""
    query = "DROP TABLE survey_df"
    with pytest.raises(ModelRetry) as excinfo:
        run_data_query(mock_ctx, survey_name="test_survey", sql_query=query)
    assert "Invalid query. You must use a SELECT statement" in str(excinfo.value)

def test_run_data_query_duckdb_error(mock_ctx):
    """Tests that a DuckDB error raises a ModelRetry."""
    query = "SELECT non_existent_column FROM survey_df"
    with pytest.raises(ModelRetry) as excinfo:
        run_data_query(mock_ctx, survey_name="test_survey", sql_query=query)
    assert "Invalid DuckDB query. Error:" in str(excinfo.value)
