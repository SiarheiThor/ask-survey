# Copilot Instructions for AI Agents

## Project Overview
This codebase analyzes mental health survey data, focusing on segmentation, statistical analysis, and agent-based insights. The main logic is organized under `insight_bot/` and `data/`, with supporting scripts in `examples/`.

## Architecture & Data Flow
- **Data**: Raw survey data is in `data/raw_surveys/`. Preprocessing scripts in `data/preprocessing/` clean and transform data, outputting results to `data/processed/`.
- **Analysis**: Segmentation and statistical results are stored in JSON files (e.g., `segmentation_analysis.json`).
- **Agents**: Core agent logic lives in `insight_bot/core/` and `insight_bot/api/`. Agents perform classification, segmentation, and data finding tasks.
- **LLM Integration**: LLM models and prompt logic are in `insight_bot/llm/`.
- **Examples**: Example apps and workflows are in `examples/`.

## Developer Workflows
- **Run Analysis**: Use scripts in `data/preprocessing/` to process raw data and generate analysis files. Example: `python data/preprocessing/generate_segmentation_analysis.py`.
- **Agent Execution**: Main agent entry points are in `insight_bot/core/` and `insight_bot/api/`. Example: `python insight_bot/core/segmentation_analyst_agent.py`.
- **Testing**: Place tests in `tests/`. Run with `pytest`.
- **Debugging**: Use log files in `logs/` for agent runs and troubleshooting.

## Project-Specific Patterns
- **Segmentation Analysis**: Results are stored as nested JSON objects with keys like `Gender__work_interfere` and `tech_company__benefits`. Each contains summary, chi-square, p-value, and interpretation.
- **Agents**: Each agent is a Python class with a clear responsibility (e.g., segmentation, classification). Agents communicate via method calls and shared data files.
- **Preprocessing**: Scripts follow a pipeline pattern—read raw data, clean, transform, and output processed files.
- **Configuration**: Minimal config; most parameters are hardcoded or passed via script arguments.

## Integration Points
- **External Dependencies**: Standard Python data stack (pandas, numpy, scipy). LLM integration is modular in `insight_bot/llm/`.
- **Cross-Component Communication**: Data is passed via JSON files and direct method calls between agent classes.

## Conventions
- **File Naming**: Use descriptive names for analysis and agent files (e.g., `segmentation_analyst_agent.py`).
- **Directory Structure**: Keep raw, processed, and example data/scripts separate.
- **Logging**: Agent runs are logged in timestamped files under `logs/`.

## Examples
- To generate segmentation analysis: `python data/preprocessing/generate_segmentation_analysis.py`
- To run a segmentation agent: `python insight_bot/core/segmentation_analyst_agent.py`
- To test: `pytest tests/`

---
For unclear workflows or missing conventions, check `README.md` and log files. If you encounter ambiguous patterns, ask for clarification or review example scripts in `examples/`.
