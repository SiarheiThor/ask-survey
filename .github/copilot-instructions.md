# Copilot Instructions for AI Agents

## Project Overview

This project, "InsightBot," is a Python-based, tool-augmented chatbot designed for interactive survey data analysis. The primary goal of this Proof of Concept (POC) is to create a powerful terminal-based interface for analyzing survey data using natural language.

It leverages a Large Language Model (LLM) to understand user queries and uses a suite of specialized tools to provide insights from the data.

## Architecture

The architecture is designed to be modular and scalable, with a clear separation of concerns. The Pydantic AI library forms the backbone of the agentic framework.

1.  **Core Agent (`insight_bot/core/agent.py`):** This is the central orchestrator. It takes user queries, maintains conversation history, and decides which tool to use to best answer the user. It synthesizes information from different tools into a coherent, human-readable response.

2.  **Tools (`insight_bot/tools/`):** These are specialized functions that the Core Agent can call upon. Each tool has a single, well-defined purpose. The key tools are:
    *   `survey_finder`: Locates relevant surveys.
    *   `vector_search`: Performs a semantic search over pre-computed segmentation analysis using a RAG (Retrieval-Augmented Generation) approach. This allows for quick answers to high-level questions.
    *   `data_query`: Constructs and executes SQL queries against the raw data using DuckDB for more specific, low-level data exploration. It includes a safety guardrail to prevent analysis on small sample sizes.
    *   `analysis_planner`: Helps the agent create a step-by-step plan for more complex queries that may require multiple tool calls.

3.  **Preprocessing Pipeline (`insight_bot/preprocessing/pipeline.py`):** This is an offline process that prepares the data for analysis. For a given survey, it:
    *   Generates a `metadata.json` file containing a data summary, column-to-question mappings, and data types.
    *   Performs segmentation analysis and stores the results.
    *   Creates a vector store from the segmentation analysis for the `vector_search` tool.

4.  **In-Memory Database (DuckDB):** The system uses DuckDB to run fast SQL queries directly on in-memory Pandas DataFrames, which is ideal for interactive analysis without the overhead of a traditional database.

## Conversation Flow (Terminal POC)

The user's interaction with the chatbot in the terminal follows this flow:

1.  **Initiation:** The user starts the chatbot by running `python main.py`.

2.  **User Query:** The user asks a question about the survey data (e.g., "What is the main reason for churn?").

3.  **Agent's Internal Monologue:**
    a. The agent first checks if a specific survey is already in context. If not, it might use the `survey_finder` tool or ask the user for clarification.
    b. For the user's query, the agent first prioritizes a **"top-down" approach**. It uses the `vector_search` tool to find pre-computed insights from the segmentation analysis. This is fast and efficient for general questions.
    c. If the `vector_search` does not yield a satisfactory answer, the agent adopts a **"bottom-up" approach**.
    d. It may use the `analysis_planner` to break down the question into smaller, answerable parts.
    e. It then uses the `data_query` tool to construct a precise SQL query to run against the raw data in DuckDB.
    f. The agent receives the raw data from the query.

4.  **Response Synthesis:** The agent synthesizes the information it has gathered (from vector search or direct data query) into a natural language response for the user.

5.  **Memory:** The conversation history is maintained, allowing the user to ask follow-up questions and the agent to have context for the ongoing dialogue.

## Building and Running

### Dependencies

The project's dependencies are listed in `pyproject.toml`.

### Preprocessing New Data

To analyze a new survey, the preprocessing pipeline must be run first. This will generate the necessary metadata and vector stores in the `data/processed` directory.

### Running the Application

The primary application is the command-line interface (CLI). To run it:

```bash
python main.py
```

## Development Conventions

- **Python Best Practices:** The codebase adheres to PEP 8 style guidelines for code formatting and structure. It uses type hints extensively to improve code readability and maintainability, follows modern Python idioms, and emphasizes clean, readable code. Functions and classes are documented with docstrings where appropriate.

- **Package Management:** The project uses `uv` as the package manager for fast, reliable dependency resolution and installation. Dependencies are specified in `pyproject.toml`, and the `uv.lock` file ensures reproducible and consistent environments across different setups.


- **Modular Structure:** The codebase is organized into distinct modules for the core agent, tools, preprocessing, and LLM configurations.

- **Agent-Tool Architecture:** The system follows a clear agent-tool architecture, where the central agent delegates tasks to specialized, single-purpose tools. This is a core pattern of the `pydantic-ai` framework. Check the documentation on when struggling with pydantic ai agents.

- **Type Hinting:** The code uses type hints extensively, which is encouraged by the `pydantic-ai` library.

- **Logging:** The project uses `opentelemetry` for logging and tracing, which can be configured in `main.py` to log to the console and/or a file.

- **Data-Driven Prompts:** The system dynamically constructs prompts for the LLM based on the active survey's metadata, providing the model with relevant context, such as column mappings.

## Pydantic AI Documentation Summary

This summary covers the key concepts of the `pydantic-ai` library to guide development and avoid common mistakes.

### 1. Agents

An `Agent` is the core component that orchestrates interactions with an LLM. Agents are containers for instructions, function tools, structured output types, dependency types, LLM models, and model settings. They are designed for reuse, similar to FastAPI apps, and are instantiated once and reused throughout the application.

In typing terms, agents are generic in their dependency and output types, e.g., `Agent[Foobar, list[str]]` for dependencies of type `Foobar` and outputs of type `list[str]`.

**Creation:**

```python
from pydantic_ai import Agent

# Basic agent
agent = Agent('openai:gpt-4o')

# Agent with dependencies, structured output, and settings
agent = Agent(
    'openai:gpt-4o',
    deps_type=MyDependencies,
    output_type=MyOutputModel,
    instructions="Use the customer's name while replying.",
    model_settings=ModelSettings(temperature=0.5)
)
```

- The first argument is the LLM to use (e.g., `'openai:gpt-4o'`).
- `deps_type`: A class (often a `dataclass`) defining dependencies accessible to tools and instructions.
- `output_type`: A `pydantic.BaseModel` defining the structured output; the agent ensures LLM output conforms to this.
- `instructions`: Static instructions for the LLM.
- `model_settings`: Default model settings like temperature, max_tokens.

**Running Agents:**

Agents can be run in four ways:

- `agent.run(user_prompt, ...)`: Async method returning a `RunResult`.
- `agent.run_sync(user_prompt, ...)`: Synchronous version.
- `agent.run_stream(user_prompt, ...)`: Async context manager for streaming final output.
- `agent.iter(user_prompt, ...)`: Context manager for iterating over the agent's graph nodes.

All methods accept parameters like `deps`, `message_history`, `model_settings`, `usage_limits`.

**Streaming and Events:**

- `run_stream()` streams final output but stops on first matching `output_type`.
- `run()` with `event_stream_handler` streams all events, including tool calls.
- `iter()` provides node-by-node iteration for deep control, allowing streaming of events and output.

### 2. Tools

Function tools allow models to perform actions and retrieve information to generate responses. They augment the model's capabilities, similar to the "R" in RAG (Retrieval-Augmented Generation), but are more general-purpose than vector search.

Tools are defined as Python functions. They can return any JSON-serializable data, including multi-modal content.

**Registration Methods:**

1. **@agent.tool decorator**: For tools needing agent context (RunContext). Default method.

   ```python
   @agent.tool
   def my_tool(ctx: RunContext[Deps], arg1: str) -> str:
       """Tool description."""
       return "result"
   ```

2. **@agent.tool_plain decorator**: For tools without context access.

   ```python
   @agent.tool_plain
   def roll_dice() -> str:
       """Roll a six-sided die."""
       return str(random.randint(1, 6))
   ```

3. **tools argument**: Pass functions or Tool instances to Agent constructor for reuse and fine control.

   ```python
   agent = Agent('openai:gpt-4o', tools=[my_tool, Tool(roll_dice, takes_ctx=False)])
   ```

4. **toolsets**: Manage collections of tools (e.g., from MCP servers) via toolsets argument.

**Tool Schema:**

- Generated from function signatures and type hints.
- Docstrings provide descriptions; supports google, numpy, sphinx styles (auto-detected or set via docstring_format).
- Parameter descriptions extracted from docstrings; enforce with require_parameter_descriptions=True.
- Single parameter tools (e.g., Pydantic models) get simplified schemas.

Example schema:

```python
@agent.tool_plain
def foobar(a: int, b: str) -> str:
    """Get foobar.

    Args:
        a: Description of a
        b: Description of b
    """
    return f"{a} {b}"
```

Results in JSON schema with descriptions.

- Tools can be async.
- Retries set per tool: `@agent.tool(retries=N)`.
- No public attribute to access registered tools directly.

### 3. Dependency Injection

Dependencies pass data/objects to tools and instructions via `RunContext`.

**Defining Dependencies:**

```python
from dataclasses import dataclass

@dataclass
class MyDependencies:
    customer_id: int
    db: DatabaseConnection
```

**Accessing in Tools/Instructions:**

```python
@agent.tool
async def get_balance(ctx: RunContext[MyDependencies]) -> float:
    return await ctx.deps.db.get_balance(ctx.deps.customer_id)
```

- `RunContext[DepsType]` type-hints the dependency class.
- Access via `ctx.deps`.

### 4. Instructions and System Prompts

Instructions and system prompts provide context to the LLM.

- **Instructions**: Use `@agent.instructions` or `instructions` parameter. Only current agent's instructions are included; previous messages' instructions are ignored. Recommended for most cases.

- **System Prompts**: Use `@agent.system_prompt` or `system_prompt` parameter. Retained in message history for subsequent runs. Use when preserving prompts across conversations.

Both support static strings and dynamic functions returning strings based on `RunContext`.

```python
@agent.instructions
async def add_context(ctx: RunContext[Deps]) -> str:
    return f"User: {ctx.deps.user_name}"
```

### 5. RunContext

`RunContext` holds state for a run, passed to tools and instructions. For testing: `RunContext(deps=deps, model=Mock(), usage=Mock())`.

### 6. Reflection and Self-Correction

Agents handle validation errors and retries:

- Raise `ModelRetry` in tools/outputs to request retries.
- Default retries: 1; configurable per agent/tool.
- Access retry count via `ctx.retry`.

### 7. Model Errors

Unexpected model behavior raises `UnexpectedModelBehavior`. Use `capture_run_messages()` to access exchanged messages for debugging.

### 8. Additional Configuration

**Usage Limits:** Limit tokens, requests, tool calls with `UsageLimits`.

```python
agent.run_sync(prompt, usage_limits=UsageLimits(request_limit=5, tool_calls_limit=10))
```

**Model Settings:** Fine-tune requests with `ModelSettings` (temperature, max_tokens, etc.). Set at model, agent, or run level; run-level overrides.

**Conversations:** Use `message_history=result.new_messages()` for multi-run conversations.

### 9. Type Safety

Pydantic AI is type-safe by design. Agents are generic in deps and output types. Use type checkers like mypy for validation.
