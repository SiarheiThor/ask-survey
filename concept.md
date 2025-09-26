# InsightBot: A Tool-Augmented Chatbot for Survey Analysis

## 1. Concept Overview

InsightBot is a chatbot powered by a Large Language Model (LLM) augmented with a specialized set of tools. The system enables users to ask natural language questions about survey results and receive accurate, data-driven insights. It is built to be theme-agnostic, handling various types of surveys stored in CSV format.

The core principle is to augment a powerful language model with a set of specialized, reliable tools. This ensures that all factual claims and calculations are grounded in the source data, improving accuracy and preventing hallucinations.

## 2. Core Architecture

The system is composed of three primary components:

### a. Pre-processing Pipeline
Before a survey can be analyzed, it is passed through an automated pipeline that generates a structured `metadata.json` file. This file acts as a quick-reference guide for the chatbot, containing:
*   **Survey Summary:** High-level description of the survey's purpose.
*   **Column Mapping:** A dictionary linking abbreviated column names (e.g., `tech_company`) to their full-text questions ("Is your employer primarily a tech company/organization?").
*   **Data Types:** Inferred types for each column (Categorical, Numerical, Text).
*   **Standardised Demographics Profile:** Pre-calculated distributions for common demographic columns (e.g., `Age`, `Gender`, `Country`), allowing for instant answers to high-level questions about the respondent pool.

### b. Tool-Equipped LLM Agent
The "brain" of InsightBot. This agent receives the user's query, interprets their intent, and orchestrates the use of one or more specialized tools to gather the necessary information. It then synthesizes the structured data returned by the tools into a coherent, human-readable response.

### c. Specialized Tools
These are the "hands" of the agent, performing discrete, verifiable tasks. The planned tools include:

*   `survey_finder(query: str)`: Identifies the most relevant survey from a database by searching over the metadata.
*   `run_data_query(...)`: The primary analysis tool. It performs calculations on the raw CSV data, such as:
    *   **Distribution Analysis:** Calculating the frequency of answers for a question.
    *   **Cross-tabulation:** Comparing two or more variables.
    *   **Numerical Aggregation:** Calculating averages, sums, etc.
    *   **Correlation Analysis:** Measuring the relationship between two numerical columns (e.g., 'Age' vs. 'no_employees').
    *   **Comparison of Means (T-Test):** Comparing the average of a numerical variable across two different groups (e.g., comparing the average age of remote vs. non-remote workers).
    *   **Sentiment Analysis:** Analyzing the sentiment (positive, negative, neutral) of free-text columns like 'comments'.
*   `analyze_open_text(survey_id: str, column: str)`: A tool for in-depth analysis of qualitative data from open-ended questions. Best practice for gaining insights from this data involves combining topic modeling with sentiment analysis.
    *   **Topic Modeling:** Identifies the most frequently discussed topics or themes by extracting common keywords and phrases (e.g., "work-life balance", "management support"). This helps answer "What are people talking about?".
    *   **Thematic Sentiment:** For each identified topic, it analyzes the sentiment of the comments where that topic is mentioned. This provides deeper insights like "The sentiment around 'work-life balance' is largely negative."
*   `internet_search(query: str)`: Fetches external data from the web for comparative analysis.
*   `arxiv_search(query: str)`: Finds relevant academic literature for deeper context.

## 3. Key Features

### Statistical Significance Check
A critical feature built into the `run_data_query` tool. When a user's query involves filtering or segmenting the data, the tool first checks the size of the resulting data subset. If the sample size is too small (e.g., n < 30), it will not perform the analysis and will instead return a warning. This prevents the agent from presenting potentially misleading insights based on statistically insignificant data.

### Example Workflow

**User Query:** "What percentage of women in the tech industry have sought treatment for a mental health condition?"

1.  **Agent Intent Recognition:** The agent identifies the need for a segmented analysis, filtering by `Gender` and `tech_company` and then cross-tabulating with `treatment`.
2.  **Tool Call:** The agent calls `run_data_query` with the appropriate filters and analysis type.
3.  **Tool Execution & Significance Check:**
    *   The tool filters the dataset to only include respondents where `Gender` is 'Female' and `tech_company` is 'Yes'.
    *   It checks the number of remaining rows (`n`).
    *   **If `n` is sufficient:** It calculates the cross-tabulation between the filtered group and the `treatment` column and returns the raw numbers.
    *   **If `n` is insufficient:** It returns an error message indicating a small sample size.
4.  **Agent Synthesis:** Assuming the sample was sufficient, the agent receives the numerical data, calculates the requested percentage, and formulates the final answer: "For women working in the tech industry, X% have sought treatment for a mental health condition."