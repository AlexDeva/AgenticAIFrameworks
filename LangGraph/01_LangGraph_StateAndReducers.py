"""Use a TypedDict state and reducers to accumulate updates from nodes."""

import os

os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"

import operator
import sqlite3
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

DATABASE_PATH = Path(__file__).with_name("checkpoints_encrypted.db")


class LearningState(TypedDict):
    """Fields shared by all nodes in this small graph."""

    notes: Annotated[list[str], operator.add]


def add_first_note(state: LearningState) -> dict[str, list[str]]:
    """Return a partial update that the list reducer appends to state."""
    return {"notes": ["State is the data shared by graph nodes."]}


def add_second_note(state: LearningState) -> dict[str, list[str]]:
    """Return a second partial update instead of replacing existing notes."""
    return {"notes": ["A reducer defines how updates are merged."]}


def main() -> None:
    """Run the reducer graph with strict, encrypted SQLite checkpoints."""
    builder = StateGraph(LearningState)
    builder.add_node("first", add_first_note)
    builder.add_node("second", add_second_note)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)

    inner_serde = JsonPlusSerializer(
        pickle_fallback=False,
        # This graph stores only built-in values; add custom state classes explicitly.
        allowed_msgpack_modules=[],
    )
    # Reads LANGGRAPH_AES_KEY from the environment; never put the key in this file.
    encrypted_serde = EncryptedSerializer.from_pycryptodome_aes(serde=inner_serde)
    connection = sqlite3.connect(DATABASE_PATH, check_same_thread=False)
    try:
        checkpointer = SqliteSaver(connection, serde=encrypted_serde)
        graph = builder.compile(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": "state-reducer-demo"}}
        result = graph.invoke({"notes": []}, config)
        print("Final state:", result)

        snapshot = graph.get_state(config)
        print("Checkpoint values:", snapshot.values)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
