"""Compose a prompt, Ollama model, and parser with LCEL."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"


def main() -> None:
    """Run a compact LCEL chain and stream its text output."""
    prompt = ChatPromptTemplate.from_messages(
        [        (
            "system",
            "LCEL means LangChain Expression Language. Explain that it composes "
            "LangChain runnables such as prompts, models, and parsers. "
            "Answer accurately in one short sentence.",
        ), ("human", "{question}")]
    )
    model = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    chain = prompt | model | StrOutputParser()

    # Runnables share invoke, batch, stream, and async interfaces.
    for text_chunk in chain.stream({"question": "What does LCEL help compose?"}):
        print(text_chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
