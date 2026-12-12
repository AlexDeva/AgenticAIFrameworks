"""Use a Python function and an Ollama call as graph nodes."""

from typing import TypedDict

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"


class ExplanationState(TypedDict):
    """Text values passed between the graph's two nodes."""

    topic: str
    prompt: str
    answer: str


def prepare_prompt(state: ExplanationState) -> dict[str, str]:
    """Prepare a focused instruction for the model node."""
    return {"prompt": f"Explain {state['topic']} in one beginner-friendly sentence."}


def ask_ollama(state: ExplanationState) -> dict[str, str]:
    """Call the local chat model and return its text as a partial update."""
    model = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    response = model.invoke([HumanMessage(content=state["prompt"])])
    return {"answer": str(response.content)}


def main() -> None:
    """Run a deterministic node followed by a local LLM node."""
    builder = StateGraph(ExplanationState)
    builder.add_node("prepare", prepare_prompt)
    builder.add_node("ask_ollama", ask_ollama)
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "ask_ollama")
    builder.add_edge("ask_ollama", END)
    result = builder.compile().invoke(
        {"topic": "a graph node", "prompt": "", "answer": ""}
    )
    print(result["answer"])


if __name__ == "__main__":
    main()
