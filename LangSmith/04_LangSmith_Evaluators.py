"""Show code-based, LLM-judge, and trajectory evaluator patterns."""

from langchain_ollama import ChatOllama

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"


def code_evaluator(prediction: str, reference: str) -> dict[str, object]:
    """Score whether a prediction contains the expected reference text."""
    return {"key": "contains_reference", "score": reference.lower() in prediction.lower()}


def llm_judge(prediction: str, question: str) -> str:
    """Ask the local model to judge whether a short answer is relevant."""
    model = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    prompt = (
        "Reply only YES or NO. Is this answer relevant to the question?\n"
        f"Question: {question}\nAnswer: {prediction}"
    )
    return str(model.invoke(prompt).content).strip()


def trajectory_evaluator(actual_tools: list[str], expected_tools: list[str]) -> dict[str, object]:
    """Compare the agent's tool-selection path with an expected path."""
    return {"key": "tool_trajectory_match", "score": actual_tools == expected_tools}


def main() -> None:
    """Run each evaluator style on a small example."""
    prediction = "A graph is a workflow of nodes and edges."
    reference = "nodes and edges"
    print("Code evaluator:", code_evaluator(prediction, reference))
    print(
        "LLM-as-a-judge:",
        llm_judge(prediction, "What connects the steps in a graph?"),
    )
    print("Trajectory evaluator:", trajectory_evaluator(["search", "summarize"], ["search", "summarize"]))


if __name__ == "__main__":
    main()
