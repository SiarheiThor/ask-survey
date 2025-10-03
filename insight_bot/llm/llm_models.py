import os
from typing import List, Optional, Dict, Any
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelRequest, SystemPromptPart, UserPromptPart, TextPart
from dotenv import load_dotenv
import json
import traceback

load_dotenv()

class ModelSettings(BaseModel):
    """Model settings configuration"""
    temperature: float = 0.7
    # frequency_penalty: float = 0.0
    # presence_penalty: float = 0.0

# Initialize the DeepSeek model with custom configuration
deepseek_model = OpenAIChatModel(
    'deepseek-chat',
    provider='deepseek',
)
deepseek_model_reasoning = OpenAIChatModel(
    'deepseek-reasoner',
    provider='deepseek',
)


or_o3_mini = OpenAIChatModel(
    "openai/o3-mini-high",  # or any other OpenRouter model
    provider='openrouter',
)

or_deepseek_r1 = OpenAIChatModel(
    "deepseek/deepseek-r1",  # or any other OpenRouter model
    provider='openrouter',
)

or_gemini_flash_2_5 = OpenAIChatModel(
    "google/gemini-2.5-flash",  # or any other OpenRouter model openai/gpt-5 google/gemini-2.5-flash
    provider='openrouter',
)

or_grok_4 = OpenAIChatModel(
    "x-ai/grok-4",  # or any other OpenRouter model
    provider='openrouter',
)

# Available model configurations
MODEL_CONFIGS = {
    # Anthropic models
    "claude-haiku": "anthropic:claude-3-5-haiku-20241022",
    "claude-sonnet": "anthropic:claude-3-5-sonnet-20241022",
    "claude-opus": "anthropic:claude-3-opus-20240229",

    # DeepSeek models
    "deepseek-chat": deepseek_model,
    "deepseek-reasoner": deepseek_model_reasoning,

    # OpenRouter models
    "o3-mini": or_o3_mini,
    "deepseek-r1": or_deepseek_r1,
    "gemini-2.5-flash": or_gemini_flash_2_5,
    "grok-4": or_grok_4,

    # OpenAI models
    "gpt-5": "openai:gpt-5",
    "gpt-4.1": "openai:gpt-4.1",
    "gpt-4o-mini": "openai:gpt-4o-mini",

    "gpt-4o": "openai:gpt-4o",
    

}