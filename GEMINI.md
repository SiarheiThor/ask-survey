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