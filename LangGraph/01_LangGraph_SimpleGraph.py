from langgraph.graph import END, START, StateGraph
from typing import TypedDict

class State(TypedDict):
    message: str

def greet(state: State) -> dict[str, str]:
    return {"message": f"Hello, {state['message']}!"}   

def main() -> None:
    print("Running LangGraph example...")

    graph = StateGraph(State)
    graph.add_node("greet", greet)
    graph.add_edge(START, "greet")
    graph.add_edge("greet", END)

    app = graph.compile()

    result = app.invoke({"message": "World"})
    print(result)  # Output: {'message': 'Hello, World!'}   

if __name__ == "__main__":
    main()
