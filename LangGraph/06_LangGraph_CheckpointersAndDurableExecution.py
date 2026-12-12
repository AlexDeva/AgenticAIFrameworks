"""Persist graph state between calls using an in-memory checkpointer."""

import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class ConversationState(TypedDict):
    """Reducer-backed conversation history saved in each checkpoint."""

    history: Annotated[list[str], operator.add]
    new_message: str


def append_turn(state: ConversationState) -> dict[str, list[str]]:
    """Append the current message to the saved history."""
    return {"history": [state["new_message"]]}


def main() -> None:
    """Invoke one thread twice and inspect its latest checkpoint."""
    builder = StateGraph(ConversationState)
    builder.add_node("append_turn", append_turn)
    builder.add_edge(START, "append_turn")
    builder.add_edge("append_turn", END)
    app = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "conversation-demo"}}

    print("First call:", app.invoke({"history": [], "new_message": "first turn"}, config))
    print("Second call:", app.invoke({"history": [], "new_message": "second turn"}, config))
    print("Saved state:", app.get_state(config).values)
    # InMemorySaver is for examples/tests; use a durable SQLite or PostgreSQL
    # checkpointer when checkpoints must survive process restarts.


if __name__ == "__main__":
    main()
