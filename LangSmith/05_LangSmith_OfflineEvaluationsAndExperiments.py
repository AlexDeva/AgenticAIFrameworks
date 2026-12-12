"""Evaluate Ollama locally and optionally upload a LangSmith experiment."""

import argparse
import os

from langchain_ollama import ChatOllama

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"
EXAMPLES = [
    {
        "inputs": {"question": "What does a node do in a workflow graph?"},
        "outputs": {"required_terms": ["node", "workflow"]},
    },
    {
        "inputs": {"question": "What does an edge do in a workflow graph?"},
        "outputs": {"required_terms": ["edge", "node"]},
    },
]


def main() -> None:
    """Run each example locally, or launch a LangSmith experiment with --remote."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Create a LangSmith experiment from the in-memory examples.",
    )
    args = parser.parse_args()
    model = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
        num_predict=120,
    )

    # The local path is useful for learning even without a LangSmith account.
    def target(inputs: dict[str, str]) -> dict[str, str]:
        """Answer one evaluation input with the local Ollama model."""
        prompt = (
            "Answer the question in one short sentence of at most 15 words. "
            f"Question: {inputs['question']}"
        )
        return {"answer": str(model.invoke(prompt).content)}

    def exact_match(run, example) -> dict[str, object]:
        """Return a deterministic exact-match score for an experiment example."""
        answer = run.outputs["answer"].lower()
        required_terms = example.outputs["required_terms"]
        return {
            "key": "required_terms",
            "score": all(term in answer for term in required_terms),
        }

    if args.remote:
        if not os.getenv("LANGSMITH_API_KEY"):
            raise RuntimeError("Set LANGSMITH_API_KEY before using --remote.")
        from langsmith import evaluate

        results = evaluate(
            target,
            data=EXAMPLES,
            evaluators=[exact_match],
            experiment_prefix="ollama-learning",
        )
        print("LangSmith experiment:", results.experiment_name)
        return

    # A local experiment record makes every run inspectable without uploading data.
    scores = []
    for example in EXAMPLES:
        output = target(example["inputs"])
        required_terms = example["outputs"]["required_terms"]
        score = {
            "key": "required_terms",
            "score": all(term in output["answer"].lower() for term in required_terms),
        }
        scores.append(bool(score["score"]))
        print({"input": example["inputs"], "output": output, "evaluation": score})
    print(f"Local experiment score: {sum(scores)}/{len(scores)}")


if __name__ == "__main__":
    main()
