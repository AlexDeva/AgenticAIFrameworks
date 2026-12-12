"""Pause a graph at an approval point and resume it with a decision."""

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class ApprovalState(TypedDict):
    """Request details and the human decision."""

    request: str
    decision: str


def request_approval(state: ApprovalState) -> dict[str, str]:
    """Pause here until a caller resumes the graph with an approval value."""
    decision = interrupt({"question": f"Approve request: {state['request']}?"})
    return {"decision": str(decision)}


def main() -> None:
    """Run to the interrupt, then resume the same thread with a decision."""
    builder = StateGraph(ApprovalState)
    builder.add_node("approval", request_approval)
    builder.add_edge(START, "approval")
    builder.add_edge("approval", END)
    app = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "approval-demo"}}

    paused = app.invoke({"request": "Send the draft email", "decision": ""}, config)
    print("Paused state:", paused)
    completed = app.invoke(Command(resume="approved"), config)
    print("Resumed state:", completed)


if __name__ == "__main__":
    main()
