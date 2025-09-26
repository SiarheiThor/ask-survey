
import pytest
import sys
from io import StringIO

# Import the agent and its dependencies
from insight_bot.core.agent import insight_agent, InsightAgentDeps

# Import the tools to ensure they are registered with the agent, just like in main.py
from insight_bot.tools import (
    data_query,
    survey_finder,
    analysis_planner,
    vector_search,
)

@pytest.fixture
def configured_agent():
    """
    This fixture ensures that all necessary tool modules are imported,
    which registers the tools with the global `insight_agent`.
    """
    # The imports above are sufficient to configure the agent
    return insight_agent

def test_e2e_top_down_vector_search(configured_agent, capsys):
    """
    End-to-end test for the 'top-down' workflow.
    Verifies that a high-level, thematic query correctly triggers the vector search tool
    by checking the captured stdout for the tool's print statements.
    """
    query = "What is the relationship between seeking help and work interference?"
    deps = InsightAgentDeps()
    deps.active_survey = "Mental_Health_Tech"

    # Run the agent
    configured_agent.run_sync(query, deps=deps)

    # Assert that the tool's specific print statement was captured in stdout
    captured = capsys.readouterr()
    assert "Searching for segments related to" in captured.out

def test_e2e_bottom_up_sql_query(configured_agent, capsys):
    """
    End-to-end test for the 'bottom-up' workflow.
    Verifies that a specific, direct query correctly triggers the SQL data query tool
    by checking the captured stdout for the tool's print statements.
    """
    query = "How many people are there in the survey?"
    deps = InsightAgentDeps()
    deps.active_survey = "Mental_Health_Tech"

    # Run the agent
    configured_agent.run_sync(query, deps=deps)

    # Assert that the tool's specific print statement was captured in stdout
    captured = capsys.readouterr()
    assert "Attempting to execute SQL query" in captured.out
