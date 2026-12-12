from langgraph.graph import END, START, StateGraph
from typing import TypedDict

class State(TypedDict):
    count: int

def increment(state: State):
    print(f"Incrementing count: {state['count']}")
    return {"count": state['count'] + 1}

def main() -> None:

    print("Running LangGraph example...")
    graph = StateGraph(State)
    graph.add_node("increment", increment)
    graph.add_edge(START, "increment")
    graph.add_edge("increment", END)

    app = graph.compile()

    result = app.invoke({"count": 0})
    print(result)  # Output: {'count': 1}   

if __name__ == "__main__":
    main()
