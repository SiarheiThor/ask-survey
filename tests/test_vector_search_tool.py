import pytest
from unittest.mock import MagicMock
from insight_bot.tools.vector_search import search_similar_segments
from insight_bot.core.agent import InsightAgentDeps


def test_search_similar_segments_tool():
    # Create a mock context and deps
    mock_ctx = MagicMock()
    mock_deps = InsightAgentDeps()
    mock_deps.active_survey = "Mental_Health_Tech"
    mock_ctx.deps = mock_deps

    # Define a query
    query = "What is the relationship between gender and work interference?"

    # Call the tool directly
    results = search_similar_segments(mock_ctx, query)

    # Assert that the tool returns a list of results
    assert isinstance(results, list)
    assert len(results) > 0
    assert "key" in results[0]
    assert "summary_key" in results[0]
