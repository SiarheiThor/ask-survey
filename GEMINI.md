# GEMINI.md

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

An `Agent` is the core component that orchestrates interactions with an LLM.

**Creation:**

```python
from pydantic_ai import Agent

# Basic agent
agent = Agent('openai:gpt-4o')

# Agent with dependencies and a structured output
agent = Agent(
    'openai:gpt-4o',
    deps_type=MyDependencies,
    output_type=MyOutputModel
)
```

-   The first argument is the LLM to use (e.g., `'openai:gpt-4o'`).
-   `deps_type`: A class (often a `dataclass`) that defines dependencies the agent's tools can access.
-   `output_type`: A `pydantic.BaseModel` that defines the structure of the final output from the agent. The agent will use reflection to ensure the LLM's output conforms to this model.

**Execution:**

-   `agent.run_sync(...)` for synchronous execution.
-   `await agent.run(...)` for asynchronous execution.

### 2. Tools

Tools are functions that the agent can call to interact with the outside world (e.g., databases, APIs).

**Definition and Registration:**

Tools are defined as regular Python functions. There are two primary ways to register them with an agent:

1.  **Decorator (`@agent.tool`):** This is the method used in this project. The tool is decorated directly with the agent instance it belongs to. This is convenient but creates a tight coupling, making mocking in tests more complex.

    ```python
    @agent.tool
    def my_tool(arg1: str) -> str:
        """Tool description for the LLM."""
        return "result"
    ```

2.  **Agent Constructor (`tools` argument):** Tools can be passed as a list of functions to the `Agent` constructor. This is a more flexible approach that decouples the tool from the agent instance, making testing and reuse easier.

    ```python
    def my_tool(arg1: str) -> str:
        """Tool description."""
        return "result"

    agent = Agent('openai:gpt-4o', tools=[my_tool])
    ```

-   The function's docstring is used as the description for the LLM.
-   Type hints are used to generate the tool's schema for the LLM.
-   The `Agent` object does **not** have a public `function_tools` attribute to access the list of registered tools directly.

### 3. Dependency Injection

Dependency injection provides a way to pass data, connections, or other objects to tools and dynamic instruction prompts.

**Defining Dependencies:**

Create a class (usually a `dataclass`) to hold the dependencies.

```python
from dataclasses import dataclass
from my_database import DatabaseConnection

@dataclass
class MyDependencies:
    customer_id: int
    db: DatabaseConnection
```

**Accessing Dependencies in Tools:**

Dependencies are accessed through the `RunContext` object, which is automatically passed as the first argument to any tool or dynamic instruction function.

```python
from pydantic_ai import RunContext

@agent.tool
async def get_customer_balance(ctx: RunContext[MyDependencies]) -> float:
    """Returns the customer's current account balance."""
    balance = await ctx.deps.db.get_balance(ctx.deps.customer_id)
    return balance
```

-   The `RunContext` must be type-hinted with the dependency class (e.g., `RunContext[MyDependencies]`).
-   Dependencies are accessed via `ctx.deps`.

### 4. Context Injection (Dynamic Instructions)

You can dynamically add instructions to the system prompt based on the current state or dependencies. This is useful for providing context-specific information to the LLM.

**Definition:**

Use the `@agent.instructions` decorator on a function. This function receives the `RunContext` and should return a string to be added to the prompt.

```python
@agent.instructions
async def add_customer_name_to_prompt(ctx: RunContext[MyDependencies]) -> str:
    customer_name = await ctx.deps.db.get_customer_name(id=ctx.deps.customer_id)
    return f"The customer's name is {customer_name}."
```

This mechanism allows the agent to have the most relevant information for the current task, such as the active survey's column mappings in this project.

### 5. RunContext

The `RunContext` is a crucial object that holds the state for a single agent run. It is passed to tools and instruction functions.

When creating a `RunContext` for testing purposes, you need to provide the `deps`, `model` and `usage` arguments.

```python
from unittest.mock import MagicMock
from pydantic_ai import RunContext

# In a test
deps = MyDependencies(...)
ctx = RunContext(deps=deps, model=MagicMock(), usage=MagicMock())
```
