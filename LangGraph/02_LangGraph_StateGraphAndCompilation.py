"""Build, compile, and invoke a minimal StateGraph workflow."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class GreetingState(TypedDict):
    """Input and output values carried through the graph."""

    name: str
    greeting: str


def greet(state: GreetingState) -> dict[str, str]:
    """Create one greeting and return only the changed state field."""
    return {"greeting": f"Hello, {state['name']}!"}


def main() -> None:
    """Connect START and END, compile the graph, and invoke it."""
    builder = StateGraph(GreetingState)
    builder.add_node("greet", greet)
    builder.add_edge(START, "greet")
    builder.add_edge("greet", END)
    app = builder.compile()
    print(app.invoke({"name": "learner", "greeting": ""}))


if __name__ == "__main__":
    main()
