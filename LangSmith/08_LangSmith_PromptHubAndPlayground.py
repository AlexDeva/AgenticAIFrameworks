"""Use a local prompt template and optionally pull or publish a Prompt Hub prompt."""

import argparse
import os

from langchain_core.prompts import ChatPromptTemplate


def main() -> None:
    """Render a local prompt or use explicit Prompt Hub operations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pull", metavar="OWNER/PROMPT", help="Pull a trusted prompt.")
    parser.add_argument("--push", action="store_true", help="Publish the local prompt.")
    args = parser.parse_args()

    # Keep a local version available even without a LangSmith account.
    prompt = ChatPromptTemplate.from_messages(
        [("system", "Answer clearly and briefly."), ("human", "{question}")]
    )
    print("Local prompt:", prompt.invoke({"question": "What is a graph?"}).to_messages())

    if args.pull or args.push:
        if not os.getenv("LANGSMITH_API_KEY"):
            raise RuntimeError("Set LANGSMITH_API_KEY before using Prompt Hub options.")
        from langsmith import Client

        client = Client()
        if args.pull:
            # Pull only a prompt whose owner and contents you trust.
            pulled_prompt = client.pull_prompt(args.pull)
            print("Pulled prompt:", pulled_prompt)
        if args.push:
            prompt_url = client.push_prompt(
                "ollama-agentic-learning-basic",
                object=prompt,
                commit_tags=["staging"],
                description="Basic local Ollama learning prompt.",
            )
            print("Published prompt:", prompt_url)


if __name__ == "__main__":
    main()
