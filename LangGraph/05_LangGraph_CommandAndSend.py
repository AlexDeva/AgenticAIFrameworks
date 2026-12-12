"""Demonstrate direct Command routing and Send-based fan-out."""

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send


class RouteState(TypedDict):
    """Values used by the direct-routing graph."""

    number: int
    result: str


def choose_route(state: RouteState) -> Command[Literal["positive", "negative"]]:
    """Update state and jump directly to the matching node."""
    if state["number"] >= 0:
        return Command(update={"result": "Routing a non-negative number."}, goto="positive")
    return Command(update={"result": "Routing a negative number."}, goto="negative")


def positive(state: RouteState) -> dict[str, str]:
    """Complete the positive branch."""
    return {"result": f"{state['result']} Value: {state['number']}."}


def negative(state: RouteState) -> dict[str, str]:
    """Complete the negative branch."""
    return {"result": f"{state['result']} Value: {state['number']}."}


class FanOutState(TypedDict):
    """Shared input and reducer-backed output for parallel workers."""

    items: list[str]
    results: Annotated[list[str], operator.add]


def dispatch(state: FanOutState) -> list[Send]:
    """Create one worker task for each item in the input."""
    return [Send("worker", {"item": item}) for item in state["items"]]


def worker(state: dict[str, str]) -> dict[str, list[str]]:
    """Process one dispatched item and return one result."""
    return {"results": [f"Processed {state['item']}"]}


def main() -> None:
    """Run separate graphs to show Command and dynamic Send fan-out."""
    route_builder = StateGraph(RouteState)
    route_builder.add_node("route", choose_route)
    route_builder.add_node("positive", positive)
    route_builder.add_node("negative", negative)
    route_builder.add_edge(START, "route")
    route_builder.add_edge("positive", END)
    route_builder.add_edge("negative", END)
    routed = route_builder.compile().invoke({"number": -3, "result": ""})
    print("Command:", routed["result"])

    fanout_builder = StateGraph(FanOutState)
    fanout_builder.add_node("worker", worker)
    fanout_builder.add_conditional_edges(START, dispatch)
    fanout_builder.add_edge("worker", END)
    fanned_out = fanout_builder.compile().invoke(
        {"items": ["alpha", "beta", "gamma"], "results": []}
    )
    print("Send results:", fanned_out["results"])


if __name__ == "__main__":
    main()
