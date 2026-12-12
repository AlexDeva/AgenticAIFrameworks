"""Define a typed tool and inspect the local model's tool-call request."""

from typing import Annotated

from langchain_core.tools import tool
from langchain_ollama import ChatOllama

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"


@tool
def multiply(
    left: Annotated[int, "The first integer"],
    right: Annotated[int, "The second integer"],
) -> int:
    """Multiply two integers and return the product."""
    return left * right


def main() -> None:
    """Ask the model to select a tool, then execute any returned tool call."""
    model = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    response = model.bind_tools([multiply]).invoke(
        "Use the multiply tool to calculate 7 times 8. Do not calculate it yourself."
    )
    print("Model response:", response.content)
    print("Requested tool calls:", response.tool_calls)

    # Tool calls are requests; the application remains responsible for execution.
    for call in response.tool_calls:
        if call["name"] == multiply.name:
            print("Tool result:", multiply.invoke(call["args"]))

    # MCP tools can be exposed in the same way after connecting an MCP client/server.


if __name__ == "__main__":
    main()
