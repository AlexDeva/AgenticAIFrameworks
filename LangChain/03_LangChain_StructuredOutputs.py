"""Ask Ollama for a validated Pydantic object instead of free-form text."""

from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"


class StudyPlan(BaseModel):
    """A small typed response used to demonstrate structured generation."""

    topic: str = Field(description="The subject to study")
    steps: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three short learning steps",
    )


def main() -> None:
    """Generate and print an object that is validated against StudyPlan."""
    model = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        reasoning=False,
    )
    # Ollama supports JSON-schema constrained output through this model integration.
    structured_model = model.with_structured_output(StudyPlan, method="json_schema")
    plan = structured_model.invoke(
        "Return exactly three short, distinct beginner learning steps for LangGraph."
    )
    print(plan.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
