from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"
chat_model = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_URL, temperature=0, reasoning=False,)

class State(TypedDict):
    messages: Annotated[list, add_messages]

@tool
def add(a: int, b: int) -> int:
    "Add two numbers together."
    print(f"Adding {a} and {b}")
    return a + b

model_with_tools = chat_model.bind_tools([add])
# init_chat_model(chat_model, tools=[Tool.from_function(add)])

def ai_node (state: State):
    print(f"AI node received message: {state['messages']}")
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def main() -> None:
    print("Running LangGraph example...")

    tool_node = ToolNode([add])

    graph = StateGraph(State)
    graph.add_node("tool_node", tool_node)
    graph.add_node("ai_node", ai_node)

    graph.add_edge(START, "ai_node")
    graph.add_conditional_edges(
        "ai_node",
        tools_condition,
        {"tools": "tool_node", "__end__": END},
    )
    graph.add_edge("tool_node", "ai_node")

    app = graph.compile()

    result = app.invoke({"messages": [HumanMessage(content="What is 2 + 8?")]})

    print(result["messages"][-1].content)

if __name__ == "__main__":
    main()
