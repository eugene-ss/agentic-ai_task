# Weather & News AI Assistant

A multi-agent AI assistant that answers natural-language questions about **current weather** and **latest news**. Built on the OpenAI Agents,
backed by MCP (Model Context Protocol) tool servers, instrumented with OpenTelemetry and continuously evaluated with DeepEval.

---

## 1. What this is

Type a question as:

```
You: What's the weather in London and the latest tech news?
```

A **Triage Agent** decides this is a mixed question, hands the weather part off to a **Weather Agent** (which calls the Open-Meteo API via its MCP
server), then hands the news part off to a **News Agent** (which calls the GNews.io API via its MCP server) and finally returns the answer.
Every routing decision, tool call and LLM completion is captured as an OpenTelemetry.

---

## 2. Architecture


| Layer | Components | Responsibility |
|---|---|---|
| **Agent layer** | Triage / Weather / News agents (OpenAI Agents) | Reason about the user's request, pick tools, chain calls, format the final answer. |
| **Tool layer** | `weather_tool` and `news_tool` (FastMCP) | Expose typed tools (`geocode_location`, `get_current_weather`, `get_top_headlines`, ...) over MCP stdio. Each runs in its own subprocess. |
| **External APIs** | Open-Meteo (no key) and GNews.io (free key) | Provide the actual data. |

A custom [`OtelTracingProcessor`](src/agent/tracing.py) bridges every Agents trace and span into OpenTelemetry, redacts sensitive fields (API keys,
emails, phone numbers), truncates outputs, and exports to the configured sinks.

---

## 3. Repository layout

```
agentic-ai_task/
├── config/
│   └── app_config.yaml             # Application configuration properties
├── results/
│   └── evaluations/<run_id>/       # Structured JSON reports
├── src/
│   ├── settings/                   # YAML + env app settings (cached load_config)
│   ├── security/                   # Guardrails (validation + log redaction)
│   ├── main.py                     # User entrypoint
│   ├── agent/
│   │   ├── orchestrator.py         # Triage + Weather + News agents, AgentSession
│   │   └── tracing.py              # Agents -> OpenTelemetry bridge + redaction
│   ├── mcp/
│   │   ├── weather_tool.py         # Open-Meteo MCP server (geocode + weather)
│   │   └── news_tool.py            # GNews.io MCP server (headlines + search)
│   ├── model/
│   │   └── schemas.py              # Pydantic models shared across tools/agents
│   └── evaluation/
│       ├── golden_dataset.json     # 18 golden cases (4 categories)
│       ├── report.py               # Pydantic schemas for the JSON output
│       └── evaluate.py             # DeepEval pipeline -> results/evaluations/...
├── pyproject.toml
├── .env.example
└── README.md
```

---

## 4. Prerequisites

- **Python 3.12+**
- [**uv**](https://docs.astral.sh/uv/) package manager
- An **OpenAI API key** (`dial-*`). To use an OpenAI-compatible third-party endpoint instead, set `OPENAI_BASE_URL` in `.env`.
- A **GNews.io** API key (free at <https://gnews.io>) - required for the news agent

---

## 5. Setup

```bash
# 1. Install dependencies
uv sync

# 2. Copy the env template and fill in your secrets
cp .env.example .env
$EDITOR .env

# 3. (Optional) tweak any non-secret config
$EDITOR config/app_config.yaml

# 4. Run the assistant
uv run python src/main.py
```

`.env` should look like:

```bash
# OpenAI API key
OPENAI_API_KEY=dial-xxxxxxxxxxxxxxxxxxxxxxxxxxxx

# GNews.io (free tier: 100 requests/day)
GNEWS_API_KEY=your_gnews_api_key_here
```

---

## 6. Running the application

```bash
uv run python src/main.py
```

Sample session:

```
============================================================
  Weather & News AI Assistant
  Model: gpt-4
  Ask about weather or news. Type 'quit' to exit.
  (OpenTelemetry tracing enabled)
============================================================

You: What's the weather in Tokyo?
Assistant: Tokyo is currently 18 C with 62% humidity, light winds (8 km/h)
and partly cloudy skies.

You: Now show me the top tech headlines.
Assistant: Top technology headlines (US, GNews):
  1. ...
```

While the agent is working, OTel spans are streamed to stdout so you can see each handoff (`Triage Agent -> Weather Agent`), each MCP tool call
(`geocode_location`, `get_current_weather`) and each LLM generation. The `output` attribute on every span is redacted (API keys / emails / phone
numbers) and truncated to `tracing.max_output_chars`.

A single `AgentSession` is opened for the entire CLI session, so the two MCP subprocesses are spawned exactly once and reused across all turns.

---

## 7. Running the evaluation

```bash
uv run python src/evaluation/evaluate.py
```

The DeepEval judge LLM is under `evaluation.judge:` in [`config/app_config.yaml`](config/app_config.yaml)
(agents on `gpt-4`, judge on another model: `gpt-4.1-mini-2025-04-14`). Concurrency is throttled by `evaluation.max_concurrent`.

For each of the 18 golden test cases:

1. Sends the case through the same triage agent.
2. Scores the response with two DeepEval metrics:
   - **Answer Relevancy** (`AnswerRelevancyMetric`, threshold from config)
   - **Correctness** (`GEval` against the expected output, threshold from config)
3. Writes a fresh directory under `results/evaluations/<YYYYMMDD_HHMMSS>/` containing:

   ```
   summary.json             # aggregate metrics validated by EvaluationSummary
   evaluation_results.json  # per-case results validated by EvaluationTestCaseResult[]
   run.log                  # full plain-text log of the run
   ```

`summary.json`:

```json
{
  "run_id": "20260424_143011",
  "config": {
    "judge_llm_model": "gpt-5-2025-08-07",
    "judge_api_version": "2025-01-01-preview",
    "agent_llm_model": "gpt-4",
    "thresholds": {"relevancy": 0.7, "correctness": 0.5}
  },
  "dataset": {
    "path": "src/evaluation/golden_dataset.json",
    "size": 18,
    "categories": {"weather": 8, "news": 6, "mixed": 2, "edge_case": 2}
  },
  "metrics": {
    "answer_relevancy": {"avg": 0.83, "passed": 15, "total": 18},
    "correctness":      {"avg": 0.71, "passed": 14, "total": 18}
  },
  "duration_s": 62.4,
  "status": "completed"
}
```

`evaluation_results.json` is a list of objects, one per golden case, each with the input, expected output, actual output, both metric scores (with `reason` and `evaluation_model` per metric), the run duration and any captured error.

To add a new test case, append to
[`src/evaluation/golden_dataset.json`](src/evaluation/golden_dataset.json).

---

## 8. Key Design Decisions

### 8.1 Triage / multi-agent pattern (vs. single agent)

Three agents - a **Triage Agent** that hands off to a **Weather Agent** and a
**News Agent**.

- **Separation of concerns** - each specialist sees only its own toolset, so the LLM cannot confuse a news search with a forecast call.
- **Cleaner prompts** - each system prompt is short and focused; one big agent would need a long, mixed prompt.
- **Scalability** - adding e.g. a Stocks agent means one new specialist + one handoff edge.

Rejected alternatives: single agent with all 6 tools (prompt bloat); two agents with no triage (no clean place for mixed queries); LangGraph
(heavier, the SDK's handoff already gives us the same routing with native MCP support).

### 8.2 Geocoding as a separate MCP tool (vs. inline)

`geocode_location` is exposed as its own tool and the Weather Agent chains it with `get_current_weather` / `get_weather_forecast`. This keeps the weather tools' signatures clean (lat/lon only) and demonstrates real multi-step agentic planning. Rejected alternatives: baking geocoding into
each weather tool (messy interface, hides the chain); a hardcoded city -> coordinate map (doesn't scale).

### 8.3 DeepEval (vs. RAGAS / human)

DeepEval gives us LLM-as-judge metrics that handle natural-language outputs gracefully - exactly what we need for prose responses about weather and
news. The two-metric approach (Answer Relevancy + GEval Correctness) covers "did it answer the question?" and "did it answer it correctly?". RAGAS is
RAG-specific; human eval doesn't scale.

### 8.4 OpenTelemetry (vs. Langfuse)

| Criterion | OpenTelemetry | Langfuse |
|---|---|---|
| External dependencies | None (console/OTLP exporters work locally) | Self-hosted server or cloud account |
| Already bundled | Yes - transitive of `openai-agents` | Separate package + server |
| Vendor lock-in | None - swap exporter to Jaeger/Tempo/Datadog/Langfuse-via-OTLP | Langfuse format only |
| Scope | Whole stack (agents, MCP, HTTP) in one pipeline | LLM-focused dashboard out-of-the-box |

We chose OTel for its zero-extra-dependency footprint and standards-based upgrade path.

---

## 9. Security, Performance, Scalability

### 9.1 Security

| Concern | Status | Notes |
|---|---|---|
| Prompt-injection via user input | **Addressed** | Hard-block guardrails validate user input before `Runner.run(...)` and reject known injection patterns, oversized payloads, and control characters. |
| Prompt-injection via tool output | **Addressed** | Tool outputs are size-checked and sanitized before being returned to the LLM. |
| Unsafe LLM output leakage | **Addressed** | Final LLM output is validated before CLI print and before conversation history persistence. |
| Sensitive logging | **Addressed** | Query logging in evaluation is redacted via `sanitize_for_log(...)`; tracing output remains redacted/truncated. |
| TLS verification | **Addressed** | `httpx` uses `truststore` + the system trust store. |

Guardrail policy lives under `security.guardrails` in
[`config/app_config.yaml`](config/app_config.yaml). When enabled, violations
return a safe refusal message instead of passing through to tools or the LLM.

### 9.2 Performance / Scalability / Reliability

| Concern | Status | Notes |
|---|---|---|
| MCP subprocess cold-start | **Addressed** | `AgentSession` keeps both servers alive across all CLI turns and the entire evaluation loop. |
| HTTP connection reuse | **Addressed** | Each MCP server now uses a module-level `httpx.AsyncClient` with `Limits(max_connections=20, max_keepalive_connections=10)`. |
| Transient upstream failures | **Addressed** | Both MCP servers wrap requests in retry + exponential backoff (`apis.*.retries`). |
| Runaway agent loops | **Addressed** | `Runner.run(..., max_turns=cfg.agents.max_turns)`. |

---

## 10. Memory model

- **Short-term** - Implemented: Keeps `message_history` in memory. Each turn appends the user message and the agent's reply, so the triage agent has full context for follow-ups within the session.
- **Long-term** - Not implemented, but nice to have. Persist `message_history` per user id (Redis, SQLite, DynamoDB) and rehydrate on session start.

---