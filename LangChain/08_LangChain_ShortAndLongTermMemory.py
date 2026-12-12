"""Compare thread-scoped conversation history with namespace-scoped long-term storage."""

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"


def ask_in_thread(
    model: ChatOllama,
    conversations: dict[str, list[BaseMessage]],
    thread_id: str,
    question: str,
) -> BaseMessage:
    """Send a question and retain the exchange under its thread ID."""
    history = conversations.setdefault(thread_id, [])
    user_message = HumanMessage(content=question)
    response = model.invoke(
        [
            SystemMessage(content="Reply briefly and use the conversation history."),
            *history,
            user_message,
        ]
    )
    history.extend([user_message, response])
    return response


def main() -> None:
    """Show thread-scoped history and an explicit cross-thread memory value."""
    user_namespace = ("users", "learner-1")
    long_term_store: dict[tuple[str, str], dict[str, dict[str, str]]] = {
        user_namespace: {}
    }

    # Long-term values must be written/read explicitly by application logic.
    long_term_store[user_namespace]["learning_goal"] = {
        "text": "Learn agent workflows"
    }
    saved_goal = long_term_store[user_namespace].get("learning_goal")
    print("Long-term memory:", saved_goal)

    model = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    conversations: dict[str, list[BaseMessage]] = {}
    thread_id = "learning-session-1"

    # Reusing a thread ID restores its in-memory message history.
    first = ask_in_thread(
        model, conversations, thread_id, "My name is Alex."
    )
    print("First turn:", first.content)
    second = ask_in_thread(
        model, conversations, thread_id, "What is my name?"
    )
    print("Second turn:", second.content)


if __name__ == "__main__":
    main()
