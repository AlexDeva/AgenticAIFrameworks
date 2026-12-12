"""Stream graph state updates as each node completes."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class ProgressState(TypedDict):
    """Fields updated by the two workflow steps."""

    question: str
    status: str
    answer: str


def mark_started(state: ProgressState) -> dict[str, str]:
    """Mark the workflow as started."""
    return {"status": "Working"}


def make_answer(state: ProgressState) -> dict[str, str]:
    """Create a deterministic answer to keep the streaming demo local."""
    return {"answer": f"Received question: {state['question']}", "status": "Complete"}


def main() -> None:
    """Print update events emitted by each completed graph node."""
    builder = StateGraph(ProgressState)
    builder.add_node("start", mark_started)
    builder.add_node("answer", make_answer)
    builder.add_edge(START, "start")
    builder.add_edge("start", "answer")
    builder.add_edge("answer", END)
    app = builder.compile()

    # Change stream_mode to "values" for complete state snapshots. For model
    # token streaming, use stream_mode="messages" with an LLM-backed graph node.
    for update in app.stream(
        {"question": "What is a graph?", "status": "", "answer": ""},
        stream_mode="updates",
    ):
        print(update)


if __name__ == "__main__":
    main()
