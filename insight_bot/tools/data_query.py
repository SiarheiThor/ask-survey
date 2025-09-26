import duckdb
from pydantic_ai import ModelRetry, RunContext

from insight_bot.core.agent import InsightAgentDeps, insight_agent

MIN_SAMPLE_SIZE = 30

@insight_agent.tool
def get_demographics_profile(ctx: RunContext[InsightAgentDeps], survey_name: str) -> str:
    """
    Gets the demographics profile for a specified survey.
    """
    if not ctx.deps.active_survey:
        return "Error: No active survey has been selected. Please use the `survey_finder` and `set_active_survey` tools first."

    survey_metadata = ctx.deps._get_survey_metadata().get(survey_name, {})
    demographics_profile = survey_metadata.get("demographics_profile", {})
    return demographics_profile


@insight_agent.tool
def run_data_query(
    ctx: RunContext[InsightAgentDeps],
    survey_name: str,
    sql_query: str,
) -> str:
    """
    Runs a DuckDB SQL query on a specified survey's DataFrame.
    The query must be a standard SELECT statement. Do not use PRAGMA or other database introspection commands.

    A critical feature of this tool is the statistical significance check.
    If a query attempts to filter data and the resulting subset is too small
    (n < 30), the analysis is halted to prevent misleading insights.

    Args:
        ctx: Pydantic AI agent RunContext.
        survey_name: The name of the survey to query (e.g., "survey").
        sql_query: The DuckDB SQL query to execute. The virtual table name
                   in the query MUST be 'survey_df'.

    Returns:
        A string containing the query result, a reference to the result DataFrame,
        or a warning about insufficient sample size.
    """
    print(f"Attempting to execute SQL query: {sql_query}")

    # --- Query Validation Guardrail ---
    if not sql_query.strip().lower().startswith("select"):
        raise ModelRetry(
            "Invalid query. You must use a SELECT statement to query the data. "
            "Do not use PRAGMA, INFORMATION_SCHEMA, or any other command."
        )

    # Retrieve the survey DataFrame using the dependency helper
    survey_df = ctx.deps.get_survey_df(survey_name)

    # Statistical Significance Check
    # We can approximate this by checking for a WHERE clause in the SQL.
    # A more robust solution would involve a SQL parser.
    if "where" in sql_query.lower():
        try:
            # Execute a count query with the same filter to check the sample size
            lower_sql = sql_query.lower()
            where_index = lower_sql.find("where")

            # Find the end of the filtering conditions by looking for subsequent clauses
            clause_ends = []
            for clause in ["group by", "order by", "limit"]:
                idx = lower_sql.find(clause, where_index)
                if idx != -1:
                    clause_ends.append(idx)

            end_index = min(clause_ends) if clause_ends else len(sql_query)
            filtering_clauses = sql_query[where_index:end_index]

            count_query = f"SELECT COUNT(*) FROM survey_df {filtering_clauses}"

            result_count = duckdb.query_df(
                df=survey_df,
                virtual_table_name="survey_df",
                sql_query=count_query,
            ).fetchone()
            
            if result_count and result_count[0] < MIN_SAMPLE_SIZE:
                return (
                    f"Warning: The data subset for your query is too small (n={result_count[0]}) "
                    f"to provide a statistically significant insight. "
                    f"Analysis cannot proceed."
                )
        except duckdb.Error as e:
            # If the count query fails, it might be a complex query.
            # We can raise a ModelRetry to let the LLM try a different approach.
            raise ModelRetry(f"Could not verify sample size. Error: {e}")


    # Execute the main query
    try:
        result = duckdb.query_df(
            df=survey_df,
            virtual_table_name="survey_df",
            sql_query=sql_query,
        )
        result_df = result.df()
    except duckdb.Error as e:
        raise ModelRetry(f"Invalid DuckDB query. Error: {e}. Please correct the SQL syntax.")

    # Store the result and return a reference
    ref = ctx.deps.store_output(result_df)
    
    # Also return a preview of the result to the LLM
    preview = result_df.head().to_string()
    
    return f"Executed SQL. Result is stored as `{ref}`.\n\nPreview:\n{preview}"
