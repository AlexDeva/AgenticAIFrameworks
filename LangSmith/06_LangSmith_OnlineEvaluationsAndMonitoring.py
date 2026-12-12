"""Inspect recent production runs from a configured LangSmith project."""

import os


def main() -> None:
    """List a few recent root runs when LangSmith credentials are configured."""
    if not os.getenv("LANGSMITH_API_KEY"):
        print("Set LANGSMITH_API_KEY and LANGSMITH_PROJECT to inspect remote runs.")
        return

    from langsmith import Client

    client = Client()
    project = os.getenv("LANGSMITH_PROJECT", "default")
    runs = list(client.list_runs(project_name=project, is_root=True, limit=5))
    for run in runs:
        # Inspect only identifying fields; run payloads may contain sensitive inputs.
        print(
            {
                "id": str(run.id),
                "name": run.name,
                "status": run.status,
                "latency_seconds": run.latency,
            }
        )
    print(f"Read {len(runs)} recent root run(s) from project {project!r}.")
    # Online evaluators and alerts are configured in LangSmith project settings.


if __name__ == "__main__":
    main()
