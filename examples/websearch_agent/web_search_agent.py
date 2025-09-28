from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from datetime import date
import asyncio
from dotenv import load_dotenv
import http.client
import json
import os
from dataclasses import dataclass
from typing import Optional, Dict, Any
from tavily import TavilyClient, AsyncTavilyClient
# import logfire



# logfire.configure(token=os.getenv('LOGFIRE_WRITE_TOKEN'))


# Load environment variables
load_dotenv()
serper_api_key = os.getenv('SERPER_API_KEY')
tavily_api_key = os.getenv('TAVILY_API_KEY')

class SearchDependencies(BaseModel):
    max_results: int
    todays_date: str

class SearchResult(BaseModel):
    answer: str = Field(description='A clear, direct answer to the question')
    sources: list[str] = Field(description='List of sources used to generate the answer')
    token_usage: Optional[Dict[str, int]] = Field(
        default=None,
        description='Token usage statistics'
    )

class WebSearchAgent:
    def __init__(self, model: str = "openai:gpt-4o-mini", max_results: int = 6):
        self.max_results = max_results
        self.agent = Agent(
            model=model,
            deps_type=SearchDependencies,
            result_type=SearchResult,
            system_prompt=self._get_system_prompt()
        )
        self.setup_tools()

    def _get_system_prompt(self) -> str:
        return """You are a helpful AI assistant that provides clear, direct answers based on search results. 
                Your responses should be factual, concise, and well-supported by sources.
                When given a query:
                1. Identify strong keywords for searching
                2. Perform 2-3 focused searches using those keywords
                3. Analyze and combine the search results
                4. Based on the search results, create well formulated factual answer of the query.
                
                For each step you take, output a step description starting with "Step: " followed by what you're doing.
                Always maintain a neutral tone and cite your sources."""

    def setup_tools(self):
        # @self.agent.tool
        # async def get_search(ctx: RunContext[SearchDependencies], query: str, query_number: int) -> Dict[str, Any]:
        #     """Perform a search using the Serper API."""
        #     print(f"Searching for {query} with {ctx.deps.max_results} results")
        #     conn = http.client.HTTPSConnection("google.serper.dev")
        #     payload = json.dumps({
        #         "q": query,
        #         "num": ctx.deps.max_results,
        #         "location": "Switzerland",
        #         "gl": "ch",
        #     })
        #     headers = {
        #         'X-API-KEY': serper_api_key,
        #         'Content-Type': 'application/json'
        #     }
            
        #     conn.request("POST", "/search", payload, headers)
        #     res = conn.getresponse()
        #     data = res.read()
        #     print(f"Search results: {data}")
        #     return json.loads(data.decode("utf-8"))

        @self.agent.tool
        async def get_search(ctx:RunContext[SearchDependencies],query: str, query_number: int) -> Dict[str, Any]:
            """Get the search for a keyword query.

            Args:
                query: keywords to search.
            """
            tavily_client = TavilyClient(api_key=tavily_api_key)
            print(f"Search query {query_number}: {query}")
            max_results = ctx.deps.max_results
            results = tavily_client.get_search_context(query=query, max_results=max_results)

            return results

        @self.agent.system_prompt
        async def add_current_date(ctx: RunContext[SearchDependencies]) -> str:
            return (
                f"Today's date is {ctx.deps.todays_date}. "
            )

    async def process_query(self, query: str) -> Dict[str, Any]:
        """
        Process a search query and return the result with token usage statistics.
        """
        current_date = date.today()
        date_string = current_date.strftime("%Y-%m-%d")
        
        deps = SearchDependencies(
            max_results=self.max_results,
            todays_date=date_string
        )
        
        try:
            result = await self.agent.run(query, deps=deps)
            print(result)
            # Format the response
            response = {
                'answer': result.data.answer,
                'sources': result.data.sources,
                'token_usage': {
                    'prompt_tokens': result._usage.request_tokens,
                    'completion_tokens': result._usage.response_tokens,
                    'total_tokens': result._usage.total_tokens
                },
                'success': True
            }
            
        except Exception as e:
            response = {
                'answer': f"Error processing query: {str(e)}",
                'sources': [],
                'token_usage': {
                    'prompt_tokens': 0,
                    'completion_tokens': 0,
                    'total_tokens': 0
                },
                'success': False
            }
            
        return response

# Example usage (for testing)
if __name__ == "__main__":
    async def test_search():
        agent = WebSearchAgent()
        query = input("What would you like to know? ")
        result = await agent.process_query(query)
        
        if result['success']:
            print("\n=== Answer ===")
            print(result['answer'])
            
            print("\n=== Sources ===")
            for source in result['sources']:
                print(f"- {source}")
            
            print("\n=== Token Usage ===")
            usage = result['token_usage']
            print(f"Request Tokens: {usage['prompt_tokens']}")
            print(f"Response Tokens: {usage['completion_tokens']}")
            print(f"Total Tokens: {usage['total_tokens']}")
        else:
            print("Error:", result['answer'])

    asyncio.run(test_search())