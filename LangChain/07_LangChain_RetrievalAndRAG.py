"""Split local documents, retrieve relevant chunks, and answer with Ollama."""

import os
import re

from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"


def load_documents() -> list[Document]:
    """Provide in-memory source documents for this self-contained example."""
    return [
        Document(page_content="LangChain connects models, prompts, tools, and retrievers."),
        Document(page_content="A retriever selects relevant documents for a user question."),
        Document(page_content="RAG supplies retrieved context to a language model."),
    ]


def retrieve_by_keyword(query: str, documents: list[Document]) -> list[Document]:
    """Return chunks ranked by simple query-word overlap for this local demo."""
    query_words = set(re.findall(r"\w+", query.lower()))
    ranked = sorted(
        documents,
        key=lambda doc: len(query_words & set(re.findall(r"\w+", doc.page_content.lower()))),
        reverse=True,
    )
    return ranked[:2]


def main() -> None:
    """Demonstrate loading, splitting, retrieving, and grounding an answer."""
    # Chunking is independent of the retrieval strategy.
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    chunks = splitter.split_documents(load_documents())
    question = "How does retrieval help RAG?"

    # Use a vector store when an embedding-capable Ollama model is configured.
    embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL")
    if embedding_model:
        from langchain_core.vectorstores import InMemoryVectorStore
        from langchain_ollama import OllamaEmbeddings

        embeddings = OllamaEmbeddings(model=embedding_model, base_url=OLLAMA_URL)
        vector_store = InMemoryVectorStore(embeddings)
        vector_store.add_documents(chunks)
        selected = vector_store.as_retriever(search_kwargs={"k": 2}).invoke(question)
        print(f"Retrieval mode: vector search ({embedding_model})")
    else:
        # The installed qwen3 chat model does not expose Ollama embeddings.
        selected = retrieve_by_keyword(question, chunks)
        print("Retrieval mode: keyword overlap")
    context = "\n".join(document.page_content for document in selected)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer in at most three sentences using only this context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    chain = prompt | ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    answer = chain.invoke({"context": context, "question": question})
    print("Retrieved chunks:", len(selected))
    print("Answer:", answer.content)


if __name__ == "__main__":
    main()
