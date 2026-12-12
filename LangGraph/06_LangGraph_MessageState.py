from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from typing import Annotated
from operator import add
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

class State(TypedDict):
    message: Annotated[list[str], add]

def user_node(state: State):
    print(f"User node received message: {state['message']}")
    return {"message": state['message'] + [HumanMessage(content="Hello from user_node!")]}

def ai_node(state: State):
    print(f"AI node received message: {state['message']}")
    return {"message": state['message'] + [AIMessage(content="Hello from ai_node!")]}

def main() -> None:
    print("Running LangGraph example...")
    graph = StateGraph(State)
    graph.add_node("user_node", user_node)
    graph.add_node("ai_node", ai_node)
    graph.add_edge(START, "user_node")
    graph.add_edge("user_node", "ai_node")
    graph.add_edge("ai_node", END)

    app = graph.compile()

    result = app.invoke({"message": []})
    # print(result)  # Output: {'message': ['Hello from user_node!', 'Hello from ai_node!']}

    for msg in result['message']:
        if isinstance(msg, BaseMessage):
            print(f"Message type: {type(msg).__name__}, content: {msg.content}")
            
if __name__ == "__main__":
    main()
    