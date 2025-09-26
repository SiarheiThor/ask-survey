from textwrap import dedent

from pydantic_ai import Agent, RunContext

from insight_bot.core.agent import InsightAgentDeps, insight_agent
from insight_bot.llm.llm_models import or_gemini_flash_2_5

# Define the specialist agent that will ideate possible insights for vague requests.
# It has its own instructions and persona, focused on proposing high-value, data-grounded ideas.
planner_agent = Agent(
    or_gemini_flash_2_5,
    instructions=dedent(
        """
        You are an expert insights strategist and data analyst.
        Goal: When the user's request is vague or cannot be directly translated into SQL, generate possible insight ideas tailored to the active survey.
        Output: Return a numbered list of up to 5 concise ideas unless the user explicitly asked for a different number.
        For each idea include:
        - Title
        - Why it matters (1 sentence)
        - Key columns to use (use column names from the mapping, not questions)
        - Suggested analysis approach (e.g., frequency table, cross-tab, group comparison, correlation, simple regression)
        Rules:
        - Do NOT write SQL.
        - Prefer ideas that are directly supported by the available columns.
        - If the query is already precise and directly translatable to SQL, return a minimal 1–3 step execution outline instead of ideas.
        Your output should be only the numbered list.
        """
    ),
)


@insight_agent.tool
def create_analysis_plan(ctx: RunContext[InsightAgentDeps], user_query: str) -> str:
    """
    Use this tool when a user's request is vague or cannot be directly translated into SQL.
    It acts as an insights ideation specialist and returns up to 5 concise insight ideas (unless the user stated a different number).
    The main agent should then choose the most relevant ideas and execute them.
    """
    all_metadata = ctx.deps._get_survey_metadata()
    
    # It's possible no survey has been selected yet.
    if not ctx.deps.active_survey:
        return "Error: No active survey has been selected. Please use the `survey_finder` and `set_active_survey` tools first."

    survey_metadata = all_metadata.get(ctx.deps.active_survey, {})
    column_mapping = survey_metadata.get("column_mapping", {})

    if not column_mapping:
        return f"Error: No column mapping found for the active survey '{ctx.deps.active_survey}'. Cannot create a plan."

    mapping_str = "\n".join(
        f"- `{col}`: {question}" for col, question in column_mapping.items()
    )

    # Construct the full prompt for the planner agent, giving it all necessary context. TODO:To each step add the columns that will be used in the step.

    # Construct the full prompt for the planner agent, giving it all necessary context.
    prompt = dedent(
        f"""
        **User Query:** "{user_query}"

        **Survey Context:**
        You are analyzing the '{ctx.deps.active_survey}' survey.

        --- Column to Question Mapping ---
        {mapping_str}
        ------------------------------------

        Task:
        - If the request is vague or not directly SQLable, generate up to 5 numbered insight ideas (unless the user specified a different number).
        - For each idea include: Title, Why it matters, Key columns (use exact column names), Suggested analysis approach.
        - Do not write SQL.

        If the request is already precise and directly SQLable, instead return a minimal 1–3 step execution outline.
        """
    )

    response = planner_agent.run_sync(prompt)
    plan = response.output
    
    # Save the generated ideas to the shared dependency state (memory).
    ctx.deps.analysis_plan = plan
    
    return f"Successfully generated insight ideas. They have been saved and will be used in the next steps.\n\n--- Insight Ideas ---\n{plan}"
