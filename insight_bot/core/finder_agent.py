from pydantic import BaseModel, Field
from pydantic_ai import Agent

from insight_bot.llm.llm_models import or_gemini_flash_2_5


class SelectedSurvey(BaseModel):
    """A model to structure the output of the survey finder agent."""

    survey_name: str = Field(description="The name of the most relevant survey.")
    reasoning: str = Field(
        description="A brief explanation for why this survey was chosen."
    )


finder_agent = Agent(
    or_gemini_flash_2_5,
    output_type=SelectedSurvey,
    instructions=(
        "You are an expert at selecting the correct dataset for data analysis. "
        "Based on the user's question and the provided list of available surveys, "
        "your task is to identify the single best survey to answer the question. "
        "The list of surveys will include their names, summaries, and column descriptions. "
        "You must choose one from the list."
    ),
)
