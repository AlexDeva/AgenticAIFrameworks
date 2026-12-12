"""Create a small local evaluation dataset and optionally upload it."""

import argparse
import os


EXAMPLES = [
    {"inputs": {"question": "What is a graph?"}, "outputs": {"answer": "A workflow of nodes and edges."}},
    {"inputs": {"question": "What is a tool?"}, "outputs": {"answer": "A callable capability an agent can use."}},
]


def main() -> None:
    """Print local examples or create a LangSmith dataset when explicitly requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--create-remote",
        action="store_true",
        help="Create a LangSmith dataset and upload the sample examples.",
    )
    args = parser.parse_args()
    print("Local examples:", EXAMPLES)

    # Dataset creation is an explicit remote write and requires a user-provided key.
    if args.create_remote:
        if not os.getenv("LANGSMITH_API_KEY"):
            raise RuntimeError("Set LANGSMITH_API_KEY before using --create-remote.")
        from langsmith import Client

        client = Client()
        dataset = client.create_dataset(
            dataset_name="ollama-agentic-learning-examples",
            description="Small examples for local Ollama agentic AI lessons.",
        )
        client.create_examples(
            dataset_id=dataset.id,
            examples=[
                {
                    "inputs": example["inputs"],
                    "reference_outputs": example["outputs"],
                }
                for example in EXAMPLES
            ],
        )
        print("Created dataset:", dataset.name)


if __name__ == "__main__":
    main()
