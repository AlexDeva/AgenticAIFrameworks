"""Inspect a LangGraph workflow locally and show its Studio/deployment entry point."""

import os
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import traceable

os.environ.setdefault("LANGSMITH_PROJECT", "ollama-agentic-learning")


class DemoState(TypedDict):
    """State carried by the local workflow."""

    text: str


def uppercase(state: DemoState) -> dict[str, str]:
    """Transform the input text in one graph node."""
    return {"text": state["text"].upper()}


@traceable(name="studio-deployment-demo")
def run_workflow(app, text: str) -> dict[str, str]:
    """Run the graph as a traceable operation when tracing is enabled."""
    return app.invoke({"text": text})


def main() -> None:
    """Print the graph visualization and execute the compiled workflow."""
    builder = StateGraph(DemoState)
    builder.add_node("uppercase", uppercase)
    builder.add_edge(START, "uppercase")
    builder.add_edge("uppercase", END)
    app = builder.compile()
    print("Graph for Studio:", app.get_graph().draw_mermaid())
    print("Result:", run_workflow(app, "local graph ready"))
    print("For hosted deployment, follow LangGraph CLI/deployment setup for your workspace.")
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        print("Set LANGSMITH_TRACING=true to send this run to LangSmith.")


if __name__ == "__main__":
    main()
