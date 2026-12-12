"""Run a tool-calling ChatOllama loop without the LangChain Agent runtime."""

from typing import Annotated

from langchain_core.messages import ToolMessage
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
    """Run the model and execute any requested multiply tool calls."""
    model = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    model_with_tools = model.bind_tools([multiply])
    messages = [
        {
            "role": "system",
            "content": "Use the multiply tool for multiplication requests.",
        },
        {"role": "user", "content": "What is 7 times 8? Use the tool."},
    ]

    while True:
        print(f"Middleware: model is receiving {len(messages)} message(s).")
        response = model_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            break

        for tool_call in response.tool_calls:
            if tool_call["name"] != "multiply":
                raise ValueError(f"Unexpected tool requested: {tool_call['name']}")
            result = multiply.invoke(tool_call["args"])
            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

    print(response.content)


if __name__ == "__main__":
    main()
