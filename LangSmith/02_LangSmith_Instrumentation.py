"""Instrument ordinary Python functions with the LangSmith traceable decorator."""

import os

from langsmith import traceable

os.environ.setdefault("LANGSMITH_PROJECT", "ollama-agentic-learning")


@traceable(run_type="tool", name="normalize-question")
def normalize_question(question: str) -> str:
    """Normalize whitespace and case as one traceable application step."""
    return " ".join(question.split()).strip()


@traceable(run_type="chain", name="prepare-request")
def prepare_request(question: str) -> dict[str, str]:
    """Wrap a normalized question in a structured request object."""
    return {"question": normalize_question(question)}


def main() -> None:
    """Run nested traceable functions without requiring an LLM call."""
    print(prepare_request("  How   does   tracing work?  "))
    print("Remote upload is controlled by LANGSMITH_TRACING and LANGSMITH_API_KEY.")


if __name__ == "__main__":
    main()
