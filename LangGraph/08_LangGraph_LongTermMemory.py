"""Store user memory by namespace so it can be reused across graph threads."""

from langgraph.store.memory import InMemoryStore


def main() -> None:
    """Write, read, and search a simple namespace-scoped memory store."""
    store = InMemoryStore()
    user_namespace = ("users", "learner-1")

    # Namespaces separate memories for different users or applications.
    store.put(user_namespace, "preferences", {"style": "concise", "topic": "agents"})
    stored = store.get(user_namespace, "preferences")
    print("Read:", stored.value if stored else None)

    # Search is useful when the application stores multiple related memories.
    matches = store.search(user_namespace, query="agents")
    print("Search matches:", [item.value for item in matches])
    # Replace InMemoryStore with a persistent BaseStore for cross-process memory.


if __name__ == "__main__":
    main()
