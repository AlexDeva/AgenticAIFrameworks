from pydantic import BaseModel
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"
chat_model = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_URL, temperature=0, reasoning=False,)

class AIResponse(BaseModel):
    content: str

agent = create_agent(chat_model, response_format=AIResponse)

class State(TypedDict):
    is_continue: bool

def ai_node(state: State):
    print(f"AI node received state: {state}")
    query = input("You: ")
    response = agent.invoke({"messages": [{"role": "user", "content": query}]})
    print(f"AI: {response['structured_response'].content}")
    return {"is_continue": False}

def human_node(state: State):
    print(f"Human node received state: {state}")
    user_input = input("Do you want to continue? (yes/no): ")
    if user_input.strip().lower() == "yes":
        return "ai_node"
    return "__end__"

def main() -> None:
    print("Running LangGraph Human-in-the-Loop example...")
    graph = StateGraph(State)
    graph.add_node("ai_node", ai_node)

    graph.add_edge(START, "ai_node")
    graph.add_conditional_edges(
        "ai_node",
        human_node,
        {"ai_node": "ai_node", "__end__": END},
    )

    app = graph.compile()
    app.invoke({"is_continue": True})

if __name__ == "__main__":
    main()

