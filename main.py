import sys
import json
from datetime import datetime
from pathlib import Path
from typing import IO

from logging import getLogger
from insight_bot.core.agent import InsightAgentDeps
# When you import the tools, they are automatically registered with the agent
from insight_bot.tools import (
    data_query,
    survey_finder,
    analysis_planner,
    vector_search,
    web_search,
)
from pydantic_ai import Agent, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter

# OpenTelemetry imports for console logging
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace import set_tracer_provider, get_tracer_provider

# Global file handle for logging, to be closed on exit.
LOG_FILE_HANDLE: IO[str] | None = None
HISTORY_DIR = Path("logs/chat_histories")


def generate_history_filename() -> Path:
    """Generate a timestamped history file path in the history directory."""
    HISTORY_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return HISTORY_DIR / f"conversation_{timestamp}.json"


def setup_logging(log_to_file: bool = True, log_to_console: bool = True):
    """
    Sets up OpenTelemetry to export traces to the console and/or a timestamped file.
    
    Args:
        log_to_file: If True, saves logs to a file in the 'logs' directory.
        log_to_console: If True, prints logs to the standard console output.
    """
    global LOG_FILE_HANDLE
    tracer_provider = TracerProvider()

    # Console exporter (prints to stdout)
    if log_to_console:
        console_exporter = ConsoleSpanExporter(out=sys.stdout)
        console_processor = BatchSpanProcessor(console_exporter)
        tracer_provider.add_span_processor(console_processor)

    if log_to_file:
        # Create a dedicated 'logs' directory if it doesn't exist
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)

        # Generate a unique, timestamped log file name
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_file_path = log_dir / f"agent_run_{timestamp}.log"

        # File exporter
        LOG_FILE_HANDLE = open(log_file_path, "a", encoding="utf-8")
        
        # Add a human-readable header to the log file
        LOG_FILE_HANDLE.write(f"# Log session started at: {datetime.now().isoformat()}\n\n")

        file_exporter = ConsoleSpanExporter(out=LOG_FILE_HANDLE)
        file_processor = BatchSpanProcessor(file_exporter)
        tracer_provider.add_span_processor(file_processor)
        print(f"[Logging to file enabled: {log_file_path}]")

    # Set the global tracer provider
    set_tracer_provider(tracer_provider)

    # Instrument all pydantic-ai Agent instances
    Agent.instrument_all()
    if log_to_console:
        print("[Logging to console enabled: Agent interactions will be printed below.]")


def main():
    """Main function to run the InsightBot agent."""
    try:
        # Setup logging first. You can disable console or file logging here.
        setup_logging(log_to_file=True, log_to_console=False)

        # Initialize the agent dependencies
        deps = InsightAgentDeps()

        # Welcome message
        print("\nWelcome to InsightBot.")
        
        # Fetch and display available surveys
        try:
            all_metadata = deps._get_survey_metadata()
            if all_metadata:
                print("I have access to the following surveys:")
                for name, meta in all_metadata.items():
                    summary = meta.get('survey_summary', 'No description available.')
                    print(f"- **{name}**: {summary.strip()}")
            else:
                print("I don't have access to any surveys at the moment.")
        except Exception as e:
            print(f"Could not load survey information: {e}")

        print("\nHow can I help you analyze the survey data today?")
        print("Type 'exit' to end the conversation.")
        print("Type '/new' to start a new conversation (and clear history).")

        message_history: list[ModelMessage] = []
        current_history_file = generate_history_filename()

        # Remove history loading code since we don't load previous conversations

        # The tools are automatically registered when their modules are imported.
        # We assign them to _ to prevent linters from complaining about unused imports.
        _ = survey_finder
        _ = data_query
        _ = analysis_planner
        _ = vector_search
        _ = web_search

        # Simple conversation loop
        while True:
            user_prompt = input("\n> ")
            if user_prompt.lower() == "exit":
                print("Goodbye!")
                break
            
            if user_prompt.lower() == "/new":
                print("Starting a new conversation.")
                deps = InsightAgentDeps()
                message_history = []
                current_history_file = generate_history_filename()
                continue

            # The agent is implicitly used here because the tools are attached to it
            try:
                result = survey_finder.insight_agent.run_sync(
                    user_prompt=user_prompt,
                    deps=deps,
                    message_history=message_history,
                )
                print(f"\nInsightBot: {result.output}")
                
                # Update the history with the messages from the last run
                message_history.extend(result.new_messages())
                try:
                    current_history_file.write_bytes(
                        ModelMessagesTypeAdapter.dump_json(message_history)
                    )
                except IOError as e:
                    print(f"Could not save chat history: {e}")

            except UnexpectedModelBehavior as e:
                print(f"\nInsightBot: I'm sorry, I encountered an issue and couldn't process your request. Please try again or rephrase your question.")
                print(f"Error details: {e}")

    finally:
        # Shut down the tracer provider to flush all spans before closing the file.
        tracer_provider = get_tracer_provider()
        if hasattr(tracer_provider, "shutdown"):
            tracer_provider.shutdown()

        if LOG_FILE_HANDLE:
            LOG_FILE_HANDLE.close()
            print("\nLog file closed.")


if __name__ == "__main__":
    main()
