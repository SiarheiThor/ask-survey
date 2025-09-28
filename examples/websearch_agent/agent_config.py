from pydantic import BaseModel
from typing import Dict, Any
from models_api_settings.ai_api_config import MODEL_CONFIGS

class WebSearchAgentConfig(BaseModel):
    name: str = "Web Search Agent"
    description: str = "An agent that performs web searches and provides detailed answers with sources"
    model: str = MODEL_CONFIGS["gpt-4o-mini"]
    max_results: int = 6
    system_prompt: str = """You are a helpful AI assistant that provides clear, direct answers based on search results. 
                          Your responses should be factual, concise, and well-supported by sources."""
    
    class Config:
        arbitrary_types_allowed = True

# Dictionary to store all available agents
AVAILABLE_AGENTS = {
    "websearch": WebSearchAgentConfig()
}

WEBSEARCH_CONFIG = {
    "model": MODEL_CONFIGS["gpt-4o-mini"],
    "max_results": 6,
    "system_prompt": """You are a helpful AI assistant..."""
}
