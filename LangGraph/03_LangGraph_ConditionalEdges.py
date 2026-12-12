from langgraph.graph import END, START, StateGraph
from typing import TypedDict

class State(TypedDict):
    prompt: str
    category: str
    message: str

def init_ai(state: State):
    print(f"Initializing AI with prompt: {state['prompt']} and category: {state['category']}")
    return {"message": f"AI initialized with prompt '{state['prompt']}' in category '{state['category']}'."}

def math_solver(state: State):
    print(f"Solving math problem with prompt: {state['prompt']}")
    return {"message": f"Math solution for prompt '{state['prompt']}'."}

def health_advisor(state: State):
    print(f"Providing health advice with prompt: {state['prompt']}")
    return {"message": f"Health advice for prompt '{state['prompt']}'."}

def select_agent(state: State):
    if state['category'] == 'math':
        return "math_solver"
    elif state['category'] == 'health':
        return "health_advisor"
    else:
        raise ValueError(f"Unknown category: {state['category']}")

def main() -> None:
    print("Running LangGraph example...")

    graph = StateGraph(State)
    graph.add_node("init_ai", init_ai)
    graph.add_node("math_solver", math_solver)
    graph.add_node("health_advisor", health_advisor)

    graph.add_edge(START, "init_ai")
    graph.add_conditional_edges("init_ai", select_agent)
    graph.add_edge("math_solver", END)
    graph.add_edge("health_advisor", END)

    app = graph.compile()

    result_math = app.invoke({"prompt": "Solve x^2 + 2x - 3 = 0", "category": "math"})
    print(result_math)  # Output: {'message': 'Math solution for prompt ...'}

    result_health = app.invoke({"prompt": "What are the benefits of a balanced diet?", "category": "health"})
    print(result_health)  # Output: {'message': 'Health advice for prompt ...'} 

if __name__ == "__main__":
    main()