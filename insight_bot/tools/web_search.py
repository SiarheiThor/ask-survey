from insight_bot.core.agent import insight_agent, InsightAgentDeps
from pydantic_ai import RunContext
from typing import Optional

# Import the type hint separately to avoid circular imports at runtime
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from insight_bot.core.web_search_agent import WebSearchAgent

# Use a global variable to hold the agent instance.
# This ensures the agent is a singleton and not re-initialized on every tool call.
_web_search_agent: Optional["WebSearchAgent"] = None


def get_web_search_agent() -> "WebSearchAgent":
    """
    Initializes and returns the WebSearchAgent, creating it only if it doesn't already exist.
    This is a form of lazy initialization that also defers imports.
    """
    global _web_search_agent
    if _web_search_agent is None:
        # Import locally to prevent loading heavy dependencies at startup
        from insight_bot.core.web_search_agent import WebSearchAgent
        _web_search_agent = WebSearchAgent()
    return _web_search_agent


@insight_agent.tool
async def compare_with_web_search(
    ctx: RunContext[InsightAgentDeps],
    query: str,
    internal_context: str | None = None,
) -> str:
    """
    Performs a web search to answer a query or to compare internal findings with publicly available information.

    Args:
        query: The user's query for the web search.
        internal_context: A summary of internal findings (e.g., from a survey) to be compared with web search results.
    """
    # Get the agent instance using the lazy initialization function.
    web_search_agent = get_web_search_agent()
    
    result = await web_search_agent.process_query(query, internal_context=internal_context)
    if result['success']:
        answer = result['answer']
        sources = "\nSources:\n" + "\n".join(f"- {s}" for s in result['sources'])
        return answer + sources
    else:
        return result['answer']
