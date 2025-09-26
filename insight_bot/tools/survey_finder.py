import json

from pydantic_ai import RunContext

from insight_bot.core.agent import InsightAgentDeps, insight_agent
from insight_bot.core.finder_agent import SelectedSurvey, finder_agent


@insight_agent.tool
def survey_finder(ctx: RunContext[InsightAgentDeps], query: str) -> str:
    """
    Uses an LLM agent to find the most relevant survey for a user's query.

    Args:
        ctx: Pydantic AI agent RunContext.
        query: A natural language query describing the topic of interest.

    Returns:
        A formatted string identifying the most relevant survey and the reasoning.
    """
    all_metadata = ctx.deps._get_survey_metadata()

    if not all_metadata:
        return "No surveys found in the processed data directory."

    # Format the survey information for the finder agent
    surveys_context = []
    for survey_name, metadata in all_metadata.items():
        summary = metadata.get("survey_summary", "No summary.")
        columns = ", ".join(metadata.get("column_mapping", {}).keys())
        surveys_context.append(
            f"Survey Name: {survey_name}\n"
            f"Summary: {summary}\n"
            f"Columns: {columns}\n"
        )

    formatted_context = "---\n".join(surveys_context)

    # Construct the prompt for the finder agent
    finder_prompt = (
        f'User Question: "{query}"\n\n'
        f"Available Surveys:\n{formatted_context}"
    )

    # Run the finder agent
    try:
        result = finder_agent.run_sync(finder_prompt)
        selected_survey: SelectedSurvey = result.output

        # Return only the name of the survey for a cleaner, more direct output.
        return selected_survey.survey_name
    except Exception as e:
        # If the finder agent fails, fallback to listing all surveys
        all_surveys = [
            f"- **{name}**: {meta.get('survey_summary', 'No description available.').strip()}"
            for name, meta in all_metadata.items()
        ]
        return (
            f"The survey selection agent failed with error: {e}. "
            "Here are all available surveys:\n" + "\n".join(all_surveys)
        )


@insight_agent.tool
def set_active_survey(ctx: RunContext[InsightAgentDeps], survey_name: str) -> str:
    """
    Sets a survey as the active one for the 'run_data_query' tool.

    Args:
        ctx: Pydantic AI agent RunContext.
        survey_name: The name of the survey to set as active.

    Returns:
        A confirmation message.
    """
    try:
        ctx.deps.get_survey_df(survey_name)
        ctx.deps.active_survey = survey_name
        return f"'{survey_name}' is now the active survey. You can proceed with querying it."
    except FileNotFoundError:
        return f"Error: Survey '{survey_name}' not found. Please choose from the list of available surveys."
