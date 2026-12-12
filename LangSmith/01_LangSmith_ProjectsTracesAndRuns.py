"""Trace an Ollama call and a nested application step in LangSmith."""

import os

from langchain_ollama import ChatOllama
from langsmith import traceable

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"
os.environ.setdefault("LANGSMITH_PROJECT", "ollama-agentic-learning")


@traceable(name="ask-local-ollama")
def ask_local_model(question: str) -> str:
    """Call the local model; tracing is sent only when LangSmith tracing is enabled."""
    model = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    return str(
        model.invoke(
            "A LangSmith trace groups the runs for one end-to-end execution. "
            f"Explain this in one sentence: {question}"
        ).content
    )


@traceable(name="answer-question")
def answer_question(question: str) -> str:
    """Create a root run that contains the nested model-call run."""
    return ask_local_model(question)


def main() -> None:
    """Run a local question and explain when the trace will appear remotely."""
    print(answer_question("In one sentence, what is a LangSmith trace?"))
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        print("Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY to upload traces.")


if __name__ == "__main__":
    main()
