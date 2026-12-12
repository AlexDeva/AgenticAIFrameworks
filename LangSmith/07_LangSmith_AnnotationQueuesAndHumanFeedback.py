"""Capture local human feedback or optionally create a LangSmith review queue."""

import argparse
import os


def main() -> None:
    """Show a sample annotation and offer explicit interactive/remote actions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", action="store_true", help="Enter a local rating.")
    parser.add_argument(
        "--create-queue",
        action="store_true",
        help="Create a review queue in the configured LangSmith workspace.",
    )
    args = parser.parse_args()
    sample = {"run_id": "local-demo-run", "answer": "A graph is made of nodes and edges."}
    print("Sample for review:", sample)

    # Collect local feedback without sending the sample to an external service.
    if args.interactive:
        rating = input("Rate the answer from 1 to 5: ").strip()
        comment = input("Optional comment: ").strip()
        print({"rating": rating, "comment": comment})
    else:
        print("Example feedback: rating=5, comment='Clear and correct'.")

    # Queue creation is an explicit remote write.
    if args.create_queue:
        if not os.getenv("LANGSMITH_API_KEY"):
            raise RuntimeError("Set LANGSMITH_API_KEY before using --create-queue.")
        from langsmith import Client

        queue = Client().create_annotation_queue(
            name="ollama-agent-review",
            description="Human review queue for local Ollama agent examples.",
            rubric_instructions="Rate correctness and clarity from 1 to 5.",
        )
        print("Created annotation queue:", queue.name)


if __name__ == "__main__":
    main()
