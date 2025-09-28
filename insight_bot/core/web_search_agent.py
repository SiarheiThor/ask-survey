from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext, UsageLimits
from datetime import date
import asyncio
from dotenv import load_dotenv
import os
from typing import Optional, Dict, Any
from tavily import TavilyClient

# Load environment variables
load_dotenv()
tavily_api_key = os.getenv('TAVILY_API_KEY')

class WebSearchDependencies(BaseModel):
    max_results: int
    todays_date: str

class WebSearchResult(BaseModel):
    answer: str = Field(description='A clear, direct answer to the question, synthesizing information from search results.')
    sources: list[str] = Field(description='List of URLs for the sources used to generate the answer.')

class WebSearchAgent:
    def __init__(self, model: str = "openai:gpt-4o-mini", max_results: int = 5):
        self.max_results = max_results
        self.agent = Agent(
            model=model,
            deps_type=WebSearchDependencies,
            output_type=WebSearchResult,
            system_prompt=self._get_system_prompt()
        )
        self.setup_tools()

    def _get_system_prompt(self) -> str:
        return """You are a helpful AI research assistant. Your goal is to answer user questions by searching the internet and synthesizing the findings.
                When given a query:
                1.  Identify the key concepts in the query.
                2.  Perform 1-2 focused searches using relevant keywords for those concepts.
                3.  Analyze and synthesize the information from the search results to form a coherent answer.
                4.  Provide a direct answer to the user's question.
                5.  List the URLs of the sources you used.

                You can also be asked to compare findings from internal data (provided in the prompt) with what you find on the internet.
                Always maintain a neutral and factual tone.
                """

    def setup_tools(self):
        @self.agent.tool
        async def web_search(ctx: RunContext[WebSearchDependencies], query: str) -> str:
            """
            Performs a web search using the Tavily API to find information on a given topic.

            Args:
                query: The search query or keywords.
            """
            if not tavily_api_key:
                return "Error: TAVILY_API_KEY environment variable not set."
            
            try:
                tavily_client = TavilyClient(api_key=tavily_api_key)
                print(f"Performing web search for: {query}")
                results = tavily_client.get_search_context(
                    query=query, 
                    max_results=ctx.deps.max_results,
                    search_depth="advanced" # Use advanced for more comprehensive results
                )
                return results
            except Exception as e:
                return f"An error occurred during web search: {e}"

        @self.agent.system_prompt
        async def add_current_date(ctx: RunContext[WebSearchDependencies]) -> str:
            return (
                f"For your reference, today's date is {ctx.deps.todays_date}. "
                "Base your answers on the most current information available."
            )

    async def process_query(self, query: str, internal_context: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a search query and return the result with token usage statistics.
        
        Args:
            query: The user's query.
            internal_context: Optional context from internal data (e.g., survey insights) to compare with web findings.
        """
        current_date = date.today()
        date_string = current_date.strftime("%Y-%-m-%d")
        
        deps = WebSearchDependencies(
            max_results=self.max_results,
            todays_date=date_string
        )
        
        # If internal context is provided, prepend it to the query for the agent.
        if internal_context:
            query = f"Internal context: '{internal_context}'.\n\nUser query: {query}\n\nPlease compare the internal context with findings from a web search."

        try:
            result = await self.agent.run(
                query,
                deps=deps,
                usage_limits=UsageLimits(tool_calls_limit=2)
            )
            
            response = {
                'answer': result.output.answer,
                'sources': result.output.sources,
                'success': True
            }
            
        except Exception as e:
            response = {
                'answer': f"Error processing query: {str(e)}",
                'sources': [],
                'success': False
            }
            
        return response

# Example usage for standalone testing
if __name__ == "__main__":
    async def test_search():
        search_agent = WebSearchAgent()
        
        # Example with internal context
        internal_data_insight = "Our survey shows that 60% of our users prefer dark mode in applications."
        user_query = "Is dark mode popular in the software industry generally?"
        
        print(f"Testing with query: '{user_query}'")
        print(f"And internal context: '{internal_data_insight}'")

        result = await search_agent.process_query(user_query, internal_context=internal_data_insight)
        
        if result['success']:
            print("\n=== Answer ===")
            print(result['answer'])
            
            print("\n=== Sources ===")
            for source in result['sources']:
                print(f"- {source}")
            
            if result['token_usage']:
                print("\n=== Token Usage ===")
                usage = result['token_usage']
                print(f"Prompt Tokens: {usage['prompt_tokens']}")
                print(f"Completion Tokens: {usage['completion_tokens']}")
                print(f"Total Tokens: {usage['total_tokens']}")
        else:
            print("\n--- Error ---")
            print(result['answer'])

    asyncio.run(test_search())