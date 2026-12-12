"""Compose a compiled child graph inside a parent graph."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class SharedState(TypedDict):
    """A state shape shared by the child and parent workflow."""

    topic: str
    notes: str
    result: str


def create_notes(state: SharedState) -> dict[str, str]:
    """Create one note in the child workflow."""
    return {"notes": f"Key idea: {state['topic']} is processed in a subgraph."}


def summarize(state: SharedState) -> dict[str, str]:
    """Use the child workflow's note to produce the parent result."""
    return {"result": f"Summary: {state['notes']}"}


def main() -> None:
    """Compile a child graph and attach it as a node in the parent graph."""
    child_builder = StateGraph(SharedState)
    child_builder.add_node("notes", create_notes)
    child_builder.add_edge(START, "notes")
    child_builder.add_edge("notes", END)
    child_graph = child_builder.compile()

    parent_builder = StateGraph(SharedState)
    parent_builder.add_node("specialist", child_graph)
    parent_builder.add_node("summarize", summarize)
    parent_builder.add_edge(START, "specialist")
    parent_builder.add_edge("specialist", "summarize")
    parent_builder.add_edge("summarize", END)
    result = parent_builder.compile().invoke(
        {"topic": "subgraphs", "notes": "", "result": ""}
    )
    print(result["result"])


if __name__ == "__main__":
    main()
