"""Interactive terminal entry point: uv run python assistant.py."""

import argparse
import sqlite3

from agno.run.base import RunStatus

from agents.guardrails import run_guarded
from agents.invoice_agent import ConfigurationError, create_invoice_agent, friendly_error
from database.db import initialize_database
from observability.tracing import setup_tracing


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Invoice & Payment Recovery Assistant")
    parser.add_argument("--check-config", action="store_true", help="Verify local config and tools without an API call")
    parser.add_argument("--question", help="Ask one question and exit (uses Groq)")
    args = parser.parse_args()
    traced = setup_tracing()
    try:
        initialize_database()
    except (OSError, ValueError, sqlite3.Error):
        print("Database setup failed. Check data files, database permissions, and CSV formats.")
        return 1
    try:
        agent = create_invoice_agent()
    except ConfigurationError as error:
        print(friendly_error(error))
        return 1

    if args.check_config:
        # Confirm the selected configuration without printing any .env values.
        selected = agent.model.id == "openai/gpt-oss-20b"
        print("Groq API key: configured (not authenticated).")
        print("Model: openai/gpt-oss-20b." if selected else "Model: custom GROQ_MODEL configured.")
        print("Registered tools: " + ", ".join(tool.__name__ for tool in agent.tools))
        print("LangSmith tracing: on." if traced else "LangSmith tracing: off.")
        print("Configuration check passed; no API request was made.")
        return 0

    if not args.question:
        print("AI Invoice & Payment Recovery Assistant\n---------------------------------------")
        print("Type exit or quit to leave. Reminders are drafts only.\n")
    while True:
        try:
            question = args.question if args.question else input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return 0
        try:
            response = run_guarded(agent, question)
            if response.status == RunStatus.error:
                print(f"Assistant: {friendly_error(response.content)}\n")
                if args.question:
                    return 1
            else:
                print(f"Assistant: {response.content or 'No response returned. Please try again.'}\n")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            return 0
        except Exception as error:
            print(f"Assistant: {friendly_error(error)}\n")
            if args.question:
                return 1
        if args.question:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
