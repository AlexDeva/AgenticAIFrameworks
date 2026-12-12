# Ollama Agentic AI Framework Examples

Small, independent Python examples for the concepts in
[`AgenticAIFrameworkConcepts.md`](./AgenticAIFrameworkConcepts.md). Each script
can be run directly from this project root. The chat examples use the local
Ollama endpoint `http://127.0.0.1:11434` and model `qwen3:1.7b`.

## Requirements and setup

- Python 3.11 or newer (use the version selected by `py`; 3.12 is a good default).
- Ollama installed and running on this computer.
- The `qwen3:1.7b` model available locally.

In PowerShell, from this folder:

```powershell
ollama pull qwen3:1.7b
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents activation, run scripts using
`.\.venv\Scripts\python.exe` instead of `python`. Ollama Desktop normally starts
the local service automatically; otherwise run `ollama serve` in another
terminal.

If LangGraph imports fail with
`ImportError: DLL load failed while importing ormsgpack: An Application Control
policy has blocked this file`, the Windows execution policy is blocking a
required dependency. Use a Python environment permitted by your organization's
Windows Application Control policy or ask your administrator to review it; do
not bypass the policy.

## Run examples

Run one file at a time from the project root. For example:

```powershell
python LangChain\01_LangChain_ChatModels.py
```

### LangChain

| File | Concept demonstrated |
| --- | --- |
| `LangChain/01_LangChain_ChatModels.py` | Chat models, messages, normalized content blocks |
| `LangChain/02_LangChain_PromptTemplates.py` | Prompt templates, variables, optional message history |
| `LangChain/03_LangChain_StructuredOutputs.py` | Pydantic structured output |
| `LangChain/04_LangChain_ToolsAndToolCalling.py` | Typed tools and model tool-call requests; MCP integration note |
| `LangChain/05_LangChain_RunnablesAndLCEL.py` | LCEL composition and streaming |
| `LangChain/06_LangChain_AgentsAndMiddleware.py` | `create_agent`, tool loop, middleware hook |
| `LangChain/07_LangChain_RetrievalAndRAG.py` | In-memory documents, chunking, lexical/vector retrieval, grounded generation |
| `LangChain/08_LangChain_ShortAndLongTermMemory.py` | Thread checkpoints and namespace-scoped store |

### LangGraph

| File | Concept demonstrated |
| --- | --- |
| `LangGraph/01_LangGraph_StateAndReducers.py` | Typed state and list reducers |
| `LangGraph/02_LangGraph_StateGraphAndCompilation.py` | `StateGraph`, `START`/`END`, compilation |
| `LangGraph/03_LangGraph_Nodes.py` | Python and Ollama-backed nodes |
| `LangGraph/04_LangGraph_EdgesAndConditionalEdges.py` | Fixed and conditional routing |
| `LangGraph/05_LangGraph_CommandAndSend.py` | `Command` routing and `Send` fan-out |
| `LangGraph/06_LangGraph_CheckpointersAndDurableExecution.py` | Thread checkpoints and state history |
| `LangGraph/07_LangGraph_HumanInTheLoopInterrupts.py` | `interrupt()` and resume with `Command` |
| `LangGraph/08_LangGraph_LongTermMemory.py` | Namespaced `BaseStore` read/write/search |
| `LangGraph/09_LangGraph_StreamingModes.py` | Streaming node updates and other stream modes |
| `LangGraph/10_LangGraph_Subgraphs.py` | A compiled subgraph used inside a parent |

### LangSmith

| File | Concept demonstrated |
| --- | --- |
| `LangSmith/01_LangSmith_ProjectsTracesAndRuns.py` | Nested traces and project configuration |
| `LangSmith/02_LangSmith_Instrumentation.py` | `@traceable` for ordinary Python functions |
| `LangSmith/03_LangSmith_DatasetsAndExamples.py` | Local examples and optional remote dataset creation |
| `LangSmith/04_LangSmith_Evaluators.py` | Code, local LLM-as-judge, and trajectory evaluators |
| `LangSmith/05_LangSmith_OfflineEvaluationsAndExperiments.py` | Local evaluation or an optional LangSmith experiment |
| `LangSmith/06_LangSmith_OnlineEvaluationsAndMonitoring.py` | Read-only inspection of recent project runs |
| `LangSmith/07_LangSmith_AnnotationQueuesAndHumanFeedback.py` | Local feedback and optional remote review queue |
| `LangSmith/08_LangSmith_PromptHubAndPlayground.py` | Local prompt plus optional Prompt Hub pull/push |
| `LangSmith/09_LangSmith_StudioAndDeployment.py` | Graph visualization, tracing, Studio/deployment entry point |

All examples in the LangSmith folder run locally by default. Remote actions
require an API key and are either explicitly opt-in flags or read-only. Set
credentials in the current PowerShell session; never put API keys in Python
files or commit them:

```powershell
$env:LANGSMITH_API_KEY = "your-key"
$env:LANGSMITH_TRACING = "true"
$env:LANGSMITH_PROJECT = "ollama-agentic-learning"
```

Optional remote commands:

```powershell
python LangSmith\03_LangSmith_DatasetsAndExamples.py --create-remote
python LangSmith\05_LangSmith_OfflineEvaluationsAndExperiments.py --remote
python LangSmith\06_LangSmith_OnlineEvaluationsAndMonitoring.py
python LangSmith\07_LangSmith_AnnotationQueuesAndHumanFeedback.py --create-queue
python LangSmith\08_LangSmith_PromptHubAndPlayground.py --pull OWNER/PROMPT
python LangSmith\08_LangSmith_PromptHubAndPlayground.py --push
```

Review a prompt before trusting it. Pulling and publishing prompts, creating
datasets/queues, and uploading experiments interact with the configured
LangSmith workspace.

## Notes and maintenance

- The examples intentionally keep model URL/name constants near the top of
  their files so each can be understood and changed independently.
- `requirements.txt` contains the shared LangChain, Ollama, LangGraph, and
  LangSmith dependencies. After changing it, reinstall with
  `python -m pip install -r requirements.txt`.
- `InMemorySaver` and `InMemoryStore` demonstrate APIs but do not persist data
  across process restarts. Use a configured SQLite/PostgreSQL checkpointer or a
  persistent store for durable applications.
- The installed `qwen3:1.7b` Ollama model supports chat/tool use, but its local
  embedding endpoint is not implemented. The RAG example therefore uses a
  small keyword-overlap retriever by default. To switch it to semantic vector
  search, pull an embedding model and configure the optional environment
  variable before running the example:

  ```powershell
  ollama pull nomic-embed-text
  $env:OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
  python LangChain\07_LangChain_RetrievalAndRAG.py
  ```
- Tool calls, LLM output, and evaluator scores can vary by model version. Keep
  the prompts and local evaluation examples small while learning.
