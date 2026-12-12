"""Build a reusable prompt with named variables and conversation history."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"


def main() -> None:
    """Fill a chat template and send its messages to the local model."""
    # MessagesPlaceholder lets callers provide message history at invocation time.
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Explain {topic} for a {audience}. Keep it to two sentences."),
            MessagesPlaceholder("history", optional=True),
            ("human", "{question}"),
        ]
    )
    chain = prompt | ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    result = chain.invoke(
        {
            "topic": "retrieval-augmented generation",
            "audience": "beginner",
            "history": [HumanMessage(content="I am learning Gen AI.")],
            "question": "Why retrieve documents before answering?",
        }
    )
    print(result.content)


if __name__ == "__main__":
    main()
