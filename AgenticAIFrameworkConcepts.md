Key Concepts in LangChain
	1. Chat Models & Standard Content Blocks: Initializing provider-agnostic models (init_chat_model) and handling normalized message structures (SystemMessage, HumanMessage, AIMessage, ToolMessage) along with standardized content blocks for reasoning traces, citations, and multimodal inputs.
	2. Prompts & Prompt Templates: Structuring dynamic instructions with ChatPromptTemplate, MessagesPlaceholder for conversation history, and variable injection.
	3. Structured Outputs: Enforcing deterministic JSON or typed object responses from LLMs using with_structured_output() paired with Pydantic models or JSON schemas.
	4. Tools & Tool Calling: Defining external functions with the @tool decorator, writing clear docstrings/input schemas so the LLM selects parameters accurately, and integrating Model Context Protocol (MCP) servers.
	5. Runnables & LCEL (LangChain Expression Language): Composing modular steps (prompt | model | parser) that automatically support .invoke(), .batch(), .stream(), and async execution.
	6. Agents (create_agent) & Middleware: Building standard tool-calling agent loops (backed by the LangGraph runtime) and attaching Middleware hooks for cross-cutting production concerns like PII redaction, retries, context summarization, and human-in-the-loop approvals.
	7. Retrieval & RAG Building Blocks: Loading documents (DocumentLoaders), chunking text (TextSplitters), generating vector representations (Embeddings), storing them (VectorStores), and fetching context (Retrievers).
	8. Short-Term & Long-Term Memory: Managing thread-scoped conversation state via checkpointers and cross-session user memory via key-value stores (BaseStore).

Key Concepts in LangGraph
	1. State & Reducers: The shared data structure (such as a TypedDict, MessagesState, or Pydantic model) passed across graph steps, where reducers (like add_messages or operator.add) define how partial updates from nodes merge into state rather than overwriting it.
	2. StateGraph & Compilation (compile()): Building the workflow graph with StateGraph, connecting START and END, and compiling it into an executable object that supports .invoke(), .stream(), and .ainvoke().
	3. Nodes: Individual execution units—typically Python functions, async functions, or LangChain runnables—that receive the current state and return a partial state update.
	4. Edges & Conditional Edges: Fixed transitions (add_edge) that always move from one node to the next, and dynamic routing functions (add_conditional_edges) that inspect state to branch, loop, retry, or terminate.
	5. Command & Dynamic Routing (Send): Returning Command objects to update state and jump directly to a target node, or using Send in conditional edges to fan out work dynamically across parallel branches (such as map-reduce tasks).
	6. Checkpointers & Durable Execution: Saving state snapshots at super-step boundaries (keyed by thread_id) using checkpointers (in-memory for testing, SQLite or PostgreSQL for persistence), enabling fault recovery and time-travel state inspection/replay.
	7. Human-in-the-Loop (interrupt()): Pausing graph execution at critical checkpoints (such as approvals or edits), surfacing state to a user or external system, and resuming from the exact saved point once input arrives.
	8. Long-Term Memory (BaseStore): Persisting user- or namespace-scoped memories across separate threads/conversations rather than only within a single thread's checkpoint history.
	9. Streaming Modes: Streaming real-time updates out of a running graph—such as LLM tokens, state snapshots per step, or custom progress events—for responsive UIs.
	10. Subgraphs: Composing smaller graphs inside a larger parent graph to isolate state, modularize specialized agents, or build supervisor/multi-agent hierarchies.

Key Concepts in LangSmith
	1. Projects, Traces & Runs: Organizing telemetry into Projects, where each end-to-end execution is a Trace composed of nested Runs (individual LLM calls, tool executions, and retriever lookups) capturing inputs, outputs, latency, and token costs.
	2. Instrumentation (LANGSMITH_TRACING & @traceable): Enabling zero-code automatic tracing for LangChain/LangGraph apps via environment variables, and using the @traceable decorator or OpenTelemetry to trace non-LangChain Python/JS functions.
	3. Datasets & Examples: Creating versioned collections of test inputs and reference (expected) outputs—either manually or by converting failing production traces directly into regression test cases.
	4. Evaluators (Code, LLM-as-a-Judge & Trajectory): Defining scoring functions that measure deterministic rules (regex, schema validity), semantic criteria via LLM-as-a-judge (hallucination, helpfulness), or agent tool-selection paths.
	5. Offline Evaluations & Experiments: Running your agent against a dataset before deployment to generate Experiments, allowing side-by-side comparison of prompt, model, or architecture changes to catch regressions.
	6. Online Evaluations & Production Monitoring: Scoring sampled live production traces in real time, tracking quality/cost/latency trends on dashboards, and triggering alerts on anomalies.
	7. Annotation Queues & Human Feedback: Routing uncertain or flagged production runs to human reviewers to label ground-truth outputs and feed them back into training/eval datasets.
	8. Prompt Hub & Playground: Versioning prompts centrally with commit tags (prod, staging), testing prompt/model variations interactively against dataset examples, and pulling updated prompts dynamically into code.
	9. Studio & Deployment: Visually inspecting agent execution graphs in LangSmith Studio and deploying/scaling stateful agent APIs via LangSmith Deployment (or self-hosted/BYOC setups).
