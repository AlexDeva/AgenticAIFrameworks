"""Route graph execution through a conditional edge."""

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class ReviewState(TypedDict):
    """Input score and the message produced by the selected route."""

    score: int
    result: str


def route_by_score(state: ReviewState) -> Literal["pass", "retry"]:
    """Choose a node based on whether the score meets the threshold."""
    return "pass" if state["score"] >= 70 else "retry"


def passed(state: ReviewState) -> dict[str, str]:
    """Return the successful review outcome."""
    return {"result": f"Score {state['score']} passed."}


def retry(state: ReviewState) -> dict[str, str]:
    """Return guidance for a score below the threshold."""
    return {"result": f"Score {state['score']} needs another attempt."}


def main() -> None:
    """Wire fixed edges around a state-dependent conditional transition."""
    builder = StateGraph(ReviewState)
    builder.add_node("pass", passed)
    builder.add_node("retry", retry)
    builder.add_conditional_edges(START, route_by_score)
    builder.add_edge("pass", END)
    builder.add_edge("retry", END)
    graph = builder.compile()
    print(graph.invoke({"score": 82, "result": ""}))
    print(graph.invoke({"score": 45, "result": ""}))


if __name__ == "__main__":
    main()
