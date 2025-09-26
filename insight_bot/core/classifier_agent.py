from pydantic import BaseModel, Field
from pydantic_ai import Agent
from insight_bot.llm.llm_models import or_gemini_flash_2_5
import json

class ClassifiedColumns(BaseModel):
    """A model to structure the output of the classifier agent."""
    segmentation_columns: list[str] = Field(description="List of column names that are for segmentation (demographic or behavioral).")
    content_columns: list[str] = Field(description="List of column names that are for content (opinions, feelings, or subjective feedback).")

classifier_agent = Agent(
    or_gemini_flash_2_5,
    output_type=ClassifiedColumns,
    instructions=(
        "You are an expert at classifying survey questions. Based on the provided list of questions, "
        "classify them into 'segmentation' (demographic or behavioral questions about the respondent) "
        "and 'content' (questions about opinions, feelings, or subjective feedback) categories. "
        "Ignore columns that are clearly metadata like 'Timestamp'."
        "Return the result as a JSON object with two keys: 'segmentation_columns' and 'content_columns'."
    ),
)

def classify_columns(column_mapping: dict) -> ClassifiedColumns:
    """Uses an LLM agent to classify columns into segmentation and content types."""
    print("--- Starting column classification ---")
    prompt = "Please classify the following columns based on their questions:\n\n"
    prompt += json.dumps(column_mapping, indent=2)

    print("--- Calling classifier agent ---")
    result = classifier_agent.run_sync(user_prompt=prompt)
    print("--- Classifier agent finished ---")
    
    classified_output = result.output
    print(f"Segmentation columns: {classified_output.segmentation_columns}")
    print(f"Content columns: {classified_output.content_columns}")
    print("--- Finished column classification ---")
    return classified_output
