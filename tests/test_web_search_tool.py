import pytest
from unittest.mock import MagicMock
from insight_bot.tools.web_search import compare_with_web_search
from insight_bot.core.agent import InsightAgentDeps
from insight_bot.llm.llm_models import or_gemini_flash_2_5
from pydantic_ai import Agent

# Mock the main insight_agent
mock_insight_agent = Agent('openai:gpt-4o')

# Replace the tool's agent with our mock
compare_with_web_search.agent = mock_insight_agent
compare_with_web_search.agent.llm = or_gemini_flash_2_5

@pytest.mark.asyncio
async def test_compare_with_web_search_tool():
    """
    Tests the basic functionality of the compare_with_web_search tool.
    """
    # Create a mock context and deps
    mock_ctx = MagicMock()
    mock_deps = InsightAgentDeps()
    mock_ctx.deps = mock_deps

    # Define a dummy query
    query = "What are the latest trends in mental health technology?"
    internal_context = "Our survey shows a growing interest in mindfulness apps."

    # Call the tool
    result = await compare_with_web_search(mock_ctx, query, internal_context)

    # Assert that the result is a non-empty string
    assert isinstance(result, str)
    assert len(result) > 0
    print(f"Web search result: {result}")

    # Assert that the result contains some plausible keywords
    assert "mental health" in result.lower()
    assert "technology" in result.lower()
    assert "sources" in result.lower()
