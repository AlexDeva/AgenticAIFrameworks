"""Use Ollama through LangChain's standard chat-model interface."""

import json

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.messages import ToolMessage
from langchain.chat_models import init_chat_model

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"


def main() -> None:
    """Send role-based messages and inspect the normalized response."""
    # Keep the provider connection settings together for easy local changes.
    # init_chat_model keeps the application interface provider-agnostic.
    model = init_chat_model(
        OLLAMA_MODEL,
        model_provider="ollama",
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    messages = [
        SystemMessage(content="Answer in one short sentence."),
        HumanMessage(content="What is a language model?"),
    ]

    # LangChain normalizes provider responses to AIMessage, including content blocks.
    response = model.invoke(messages)
    print("Text:", response.content)
    print("Content blocks:", json.dumps(response.content_blocks, indent=2, default=str))
    # These are the normalized message roles used across chat integrations.
    tool_message = ToolMessage(content="56", tool_call_id="demo-tool-call")
    print("Message classes:", ["SystemMessage", "HumanMessage", type(response).__name__, type(tool_message).__name__])


if __name__ == "__main__":
    main()
