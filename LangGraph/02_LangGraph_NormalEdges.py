from langgraph.graph import END, START, StateGraph
from typing import TypedDict

class State(TypedDict):
    username: str

def login(state: State):
    print(f"Logging in user: {state['username']}")
    return {"message": f"Welcome, {state['username']}!"}    

def dashboard(state: State):
    print(f"Accessing dashboard for user: {state['username']}")
    return {"message": f"Dashboard for {state['username']}."}   

def main() -> None:
    print("Running LangGraph example...")

    graph = StateGraph(State)
    graph.add_node("login", login)
    graph.add_node("dashboard", dashboard)

    graph.add_edge(START, "login")
    graph.add_edge("login", "dashboard")
    graph.add_edge("dashboard", END)

    app = graph.compile()

    result = app.invoke({"username": "Alex"})
    print(result)  # Output: {'message': 'Welcome, Alex!'}  

if __name__ == "__main__":
    main()

