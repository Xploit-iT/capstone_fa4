# AI Invoice Auditor

An end-to-end system that ingests vendor invoices (PDF, DOCX, PNG), extracts and translates their contents, validates them against an ERP (purchase orders, vendors, SKUs, tax rules), stores an audit trail, and answers natural-language questions about the invoice corpus through a guarded chatbot. It runs as a set of Docker Compose services that talk to each other over HTTP using three integration styles:

- **LangGraph** orchestrates the ingestion pipeline and the RAG (retrieval-augmented generation) answer graph.
- **Google ADK** (Agent Development Kit) implements two agents: a translation agent and a business-validation agent.
- **A2A** (Agent2Agent protocol) exposes those ADK agents as network services with an agent card and bearer-token auth. The LangGraph orchestrator calls them as remote agents.
- **MCP** (Model Context Protocol) exposes the tools (extraction, ERP lookups, storage, search) as SSE tool servers that the agents and the chatbot call.

Observability is provided by **Langfuse** tracing, and responsible-AI guardrails (prompt-injection, toxicity, and PII checks) wrap the chatbot.

> Scope: this README describes the code on the `feature` branch. A few modules are described only from how they are called, and some third-party SDK details are unverified. Those spots are listed in [Known limitations](#known-limitations).

---

## Table of contents

1. [What it does](#what-it-does)
2. [Architecture at a glance](#architecture-at-a-glance)
3. [Services and ports](#services-and-ports)
4. [Repository layout](#repository-layout)
5. [Ingestion pipeline (LangGraph)](#ingestion-pipeline-langgraph)
6. [Agent-to-Agent (A2A) integration](#agent-to-agent-a2a-integration)
7. [ADK agents](#adk-agents)
8. [How LangGraph and ADK work together](#how-langgraph-and-adk-work-together)
9. [MCP tool servers](#mcp-tool-servers)
10. [Chatbot: query agent and RAG graph](#chatbot-query-agent-and-rag-graph)
11. [Responsible-AI guardrails](#responsible-ai-guardrails)
12. [Langfuse tracing](#langfuse-tracing)
13. [Persistence](#persistence)
14. [Revalidation and human feedback](#revalidation-and-human-feedback)
15. [Streamlit UI](#streamlit-ui)
16. [Offline RAG evaluation (RAGAS)](#offline-rag-evaluation-ragas)
17. [Configuration](#configuration)
18. [Running the project](#running-the-project)
19. [API reference](#api-reference)
20. [Known limitations](#known-limitations)

---

## What it does

1. **Ingest.** A background thread in the `agent` service watches `data/incoming/` every 5 seconds for `.pdf`, `.docx`, and `.png` files.
2. **Deduplicate.** The file's hash is checked against the audit store. Duplicates are skipped.
3. **Extract.** Text is pulled from the document (pdfplumber, python-docx, or Tesseract OCR with English, Spanish, and German), then structured fields are parsed with Amazon Nova Lite.
4. **Translate.** Non-English text is translated by the translation agent, a Google ADK agent reached over A2A.
5. **Validate.** The business-validation agent, another ADK agent reached over A2A, checks required fields, dates, totals, line-item arithmetic, purchase-order matching, vendor names, currency, SKUs, and tax against the ERP.
6. **Report and index.** A JSON and HTML report is written to `data/reports/`. The audit record is saved to Postgres, and text chunks and embeddings are stored in Qdrant for search.
7. **Review.** The Streamlit UI shows a dashboard, invoice list, review queue, audit trail, chatbot, and RAGAS results. Reviewers can give feedback and trigger revalidation.
8. **Ask.** The chatbot answers questions about the corpus. A tool-calling agent queries the structured records first, and semantic RAG search is the fallback.

---

## Architecture at a glance

```
                    +----------------------+
  data/incoming/ -->|  agent (FastAPI)     |<---- Streamlit UI (8501)
  (monitor thread)  |  LangGraph pipeline  |
                    |  RAG graph, guards   |
                    |  Langfuse tracing    |
                    +--+------+-----+----+-+
                       |      |     |    \
          A2A (bearer) |      |     |     MCP over SSE
        +--------------+      |     |     +-----------------------------+
        v                     |     |     v                             v
+-------------------+         |     |   extraction-mcp (8022)   knowledge-mcp (8023)
| translation-agent |         |     |   erp-mcp (8020)          storage-mcp (8021)
| ADK LlmAgent      |         |     |         |                         |
| (8010, internal)  |         |     |         v                         v
+-------------------+         |     |     mock-erp (8001)        Postgres + Qdrant
+-------------------+         |     |         |
| validation-agent  |         |     v         v
| ADK BaseAgent     |      Redis (cache)   Postgres (erp, audit, langgraph schemas)
| (8011, internal)  |
+-------------------+
```

The key idea is that each capability runs in its own container. The orchestrator (`agent`) decides *what* to do. The A2A agents handle *reasoning* (LLM translation and deterministic validation). The MCP servers handle *I/O* (files, databases, ERP, vector store). The MCP servers and mock ERP are the only components that query the databases. The Streamlit UI is the exception: it reads Postgres directly for its tables.

---

## Services and ports

Defined in [compose.yaml](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/compose.yaml).

| Service | Host port | Purpose |
|---|---|---|
| `agent` | 8000 | FastAPI app: LangGraph ingestion, monitor thread, chatbot, revalidation, feedback |
| `streamlit-ui` | 8501 | Web UI |
| `postgres` | 5432 | Schemas `audit`, `erp`, and `langgraph` in the `POSTGRES_DB` database |
| `redis` | 6379 | Disposable LLM and translation cache (no volume) |
| `qdrant` | 6333 | Vector store, collection `invoice_chunks` |
| `mock-erp` | 8001 | FastAPI read API over the `erp` schema |
| `extraction-mcp` | 8022 | MCP tools for document text and field extraction |
| `erp-mcp` | 8020 | MCP tools that proxy the ERP read API |
| `storage-mcp` | 8021 | MCP tools for duplicate checks, audit writes, and indexing |
| `knowledge-mcp` | 8023 | MCP tools for search and read queries |
| `translation-agent` | none (internal 8010) | A2A server for the translation ADK agent |
| `validation-agent` | none (internal 8011) | A2A server for the business-validation ADK agent |

Every long-running service has a healthcheck. The `agent` service waits for all MCP servers, both A2A agents, and the data stores to be healthy before it starts.

---

## Repository layout

```
.
├── compose.yaml              Service topology, env wiring, healthchecks, volumes
├── configs/
│   ├── rules.yaml            Validation tolerances and accepted currencies
│   └── persona.yaml          Translation agent persona
├── database/
│   ├── 01_init.sql           audit schema: invoice_audit, line items, discrepancies, feedback
│   ├── 02_erp_schema.sql     erp schema plus seed data (vendors, SKUs, POs)
│   └── 03_revalidation_history.sql
├── data/
│   ├── incoming/             Drop folder watched by the monitor (mounted into agent)
│   └── reports/              Generated JSON and HTML reports
├── mock-erp/                 Mock ERP FastAPI service
├── agent/                    Main Python service and all agent code (see below)
└── streamlit-ui/             Streamlit front end
```

Inside `agent/`:

| Path | Contents |
|---|---|
| [main.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/main.py) | FastAPI app, lifespan, monitor thread, revalidation, `/query`, `/feedback`, `/chat/...` |
| [graph.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/graph.py) | LangGraph ingestion graph (`build_graph`) |
| [state.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/state.py) | `State` (pipeline) and `RAGState` (chat) TypedDicts |
| [a2a_client.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/a2a_client.py) | Generic A2A client with discovery, retries, and error mapping |
| [a2a_nodes.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/a2a_nodes.py) | LangGraph nodes that call the A2A agents |
| [a2a_servers/](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/a2a_servers) | A2A server apps, agent card factory, bearer auth middleware |
| [adk_agents/](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/adk_agents) | Translation and business-validation ADK agents |
| [mcp_client.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/mcp_client.py) | MCP client used by the orchestrator |
| [mcp_servers/](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/mcp_servers) | The four FastMCP servers |
| [query_agent.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag/query_agent.py) | Tool-calling chat agent |
| [rag_graph.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag/rag_graph.py) | Self-reflective RAG LangGraph |
| [rag_rai/](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag_rai) | Guardrails ([guards.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag_rai/guards.py)) and Langfuse tracing ([tracing.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag_rai/tracing.py)) |
| [services/](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/services) | Postgres access (`db.py`), Qdrant (`qdrant_store.py`), Redis (`cache.py`) |
| [nodes/](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/nodes) | LangGraph node implementations for the ingestion pipeline |
| [eval/](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag/eval) | Offline RAGAS evaluation |
| [llm.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/llm.py), [config.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/config.py), [logging_setup.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/logging_setup.py) | Model clients, paths, logging |

---

## Ingestion pipeline (LangGraph)

The pipeline is a LangGraph `StateGraph` built in [graph.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/graph.py):

```
check_duplicate --(new)--> extract --> translate --> parse_fields
       |                                                |
       +--(duplicate)--> END                            v
                                              validate_business --> report --> index --> END
```

| Node | Implementation | Notes |
|---|---|---|
| `check_duplicate` | MCP `storage-mcp.check_duplicate_invoice` | Keyed on the file hash. Duplicates exit to `END`. |
| `extract` | MCP `extraction-mcp.extract_document_text` | pdfplumber, python-docx, or Tesseract. Paths must be inside `EXTRACTION_ALLOWED_DIR`. |
| `translate` | A2A `translation-agent` (via `a2a_nodes.translate_node_a2a`) | See [A2A](#agent-to-agent-a2a-integration). |
| `parse_fields` | MCP `extraction-mcp.parse_invoice_fields` | Nova Lite. Results are cached in Redis. |
| `validate_business` | A2A `validation-agent` (via `a2a_nodes.business_validation_node_a2a`) | Deterministic rules run inside the ADK agent. |
| `report` | Node in `agent/nodes/` | Writes `{invoice_id}.json` and `.html` to `data/reports/`. |
| `index` | MCP `storage-mcp` (`save_invoice_audit_record`, `index_invoice_vectors`, `index_invoice_metadata`) | Writes to Postgres and Qdrant. |

Design details:

- **Routing.** `route_duplicate` is a conditional edge. Only the `check_duplicate` node decides whether to continue.
- **Checkpointing.** The graph is compiled with a `PostgresSaver` checkpointer in the `langgraph` schema. `thread_id` is the invoice ID, so each invoice has its own durable checkpoint.
- **Tracing.** Each node is wrapped with `traced_node` (see [Langfuse tracing](#langfuse-tracing)).
- **Serial processing.** The monitor calls `app_graph.invoke` synchronously, so files are processed one at a time. A2A calls block that thread.

### The monitor thread

[main.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/main.py) starts a daemon thread (`_monitor_loop`) inside the FastAPI `lifespan`. Every 5 seconds it:

1. Lists `INCOMING_DIR` and picks `.pdf`, `.docx`, and `.png` files.
2. Gives each file a `uuid4` invoice ID.
3. Starts a `pipeline_trace` in Langfuse. Duplicates are skipped here, so they do not produce a trace every 5 seconds.
4. Runs the graph. Failures are recorded with `db.insert_failed_invoice`.

On shutdown, the lifespan calls `flush_langfuse()` so buffered traces are not lost.

---

## Agent-to-Agent (A2A) integration

A2A is the protocol the orchestrator uses to call the two ADK agents over HTTP, as if they were remote agents. The implementation covers the server, discovery, auth, client, and bridge.

### Server side

Each agent runs in its own container with its own ASGI app:

- [a2a_servers/translation_app.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/a2a_servers/translation_app.py) serves the translation agent on port 8010.
- [a2a_servers/validation_app.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/a2a_servers/validation_app.py) serves the business-validation agent on port 8011.

Each app calls `google.adk.a2a.utils.agent_to_a2a.to_a2a(root_agent, agent_card=card)`. ADK turns the root agent into an A2A-compliant Starlette application, which is then wrapped by `factory.build_app`.

[a2a_servers/factory.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/a2a_servers/factory.py) `build_card` creates the **AgentCard**, which remote clients read for discovery:

- `name` and `description` come from the ADK root agent.
- `url` is `A2A_PUBLIC_URL` (for example `http://translation-agent:8010/`), with a trailing slash.
- Streaming and push notifications are off, and there is one skill.
- The security scheme is `bearerAuth`.

[a2a_servers/middleware.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/a2a_servers/middleware.py) implements `BearerAuthMiddleware`:

- It is pure ASGI rather than `BaseHTTPMiddleware`, so streamed responses are not buffered.
- `/.well-known/agent-card.json` and `/.well-known/agent.json` are public, so discovery and healthchecks work without a token.
- All other requests need `Authorization: Bearer <A2A_AUTH_TOKEN>`. The comparison uses `hmac.compare_digest`. Failures return `401` with `WWW-Authenticate`.
- It logs request metadata only, never bodies, because bodies contain invoice data.
- It refuses to start with an empty token.

### Client side

[a2a_client.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/a2a_client.py) provides `A2AAgentClient`:

1. **Discovery.** It uses `A2ACardResolver` to fetch the card, checks that `card.name` matches what was expected, and caches the card.
2. **Sending.** It uses `ClientFactory(ClientConfig(streaming=False))` and `create_text_message_object`. Metadata includes `correlation_id` and `invoice_id`, and an `X-Correlation-ID` header is sent. The last event received is kept as the result.
3. **Result handling** (`_result_text`):
   - A `Message` is returned as its text.
   - A `Task` in `failed`, `rejected`, or `canceled` state raises `A2ATaskFailedError`. The detail is truncated to 200 characters because it may quote invoice values.
   - A completed `Task` returns the text of its last artifact.
4. **Retries.** Only `A2AUnavailableError` is retried, with linear backoff (`retry_backoff * attempt`, 0.5 s by default). Timeouts and auth errors are not retried.
5. **Sync bridge.** `send_text_sync` runs `asyncio.run` in a single-thread `ThreadPoolExecutor`. This lets synchronous LangGraph nodes call async A2A code even when an event loop is already running.

Error hierarchy: `A2AError` is the base. Subclasses are `A2AConfigError`, `A2AInvalidRequestError`, `A2AAuthError`, `A2AUnavailableError`, `A2ATimeoutError`, `A2ATaskFailedError` (has `.state`), and `A2AProtocolError`.

Environment variables used by the client: `TRANSLATION_AGENT_URL`, `VALIDATION_AGENT_URL`, `A2A_AUTH_TOKEN` (required), `A2A_TIMEOUT_SECONDS` (default 120), and `A2A_MAX_RETRIES` (default 2).

### The LangGraph-to-A2A bridge

[a2a_nodes.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/a2a_nodes.py) holds the two nodes that call the remote agents:

- `translate_node_a2a` sends `raw_extracted_text` and parses the reply as `TranslationResult`.
- `business_validation_node_a2a` sends `BusinessValidationInput` as JSON and parses the reply as `BusinessValidationResult`.

Clients are cached per agent name behind a lock. **Failures raise an exception.** They are never converted into an empty discrepancy list, because that would approve invoices that were never validated.

Known mismatch: the validation server declares `application/json` input, but the client sends the JSON as a text part. The agent parses the text, so it works, but the payload is not a typed A2A data part.

---

## ADK agents

Both agents are built with Google ADK (`google-adk[a2a]==1.39.1`) and live in [adk_agents/](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/adk_agents).

### Translation agent

[adk_agents/translation_agent/agent.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/adk_agents/translation_agent/agent.py):

- An `LlmAgent` that uses `LiteLlm` to call Claude Haiku 4.5 on Bedrock (`bedrock/converse/...`), with `max_output_tokens=1000`.
- `output_schema=TranslationResult` forces a structured reply. The result is stored under `output_key="translation_result"`.
- The persona is loaded from `configs/persona.yaml` on each invocation.
- `before_model_callback=check_cache` looks up a Redis entry keyed by the SHA-256 of the input text. On a hit, it returns the cached answer and the model is not called.
- `after_model_callback=store_in_cache` validates the output, strips code fences, and writes it to Redis.

### Business-validation agent

[adk_agents/business_validation_agent/agent.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/adk_agents/business_validation_agent/agent.py):

- A custom `BaseAgent` with **no LLM**. Validation is deterministic on purpose, so results are reproducible and auditable.
- `_run_async_impl` parses the input, runs `validate_business` in `asyncio.to_thread` (because the ERP gateway is blocking), and yields one `Event` whose `state_delta` contains `business_validation_result`.
- It has an `erp` field, so tests can inject a fake gateway.

[validation.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/adk_agents/business_validation_agent/validation.py) ports the old node logic. The checks run in this order:

1. Required fields are present.
2. Dates are normalized (several formats, with a dateutil fallback).
3. The total matches the line-item sum within 1%. If it does not, a tax-inclusive fallback at a flat 10% is tried.
4. The PO exists in the ERP.
5. The currency is accepted (USD, EUR, INR, GBP, from `configs/rules.yaml`).
6. The vendor name matches the ERP vendor.
7. The PO currency matches the invoice currency.
8. Per-line quantity and unit price are checked against the PO (`_pct_diff`; unit-price tolerance 5%).
9. Each SKU is known to the ERP.
10. Tax is checked against the ERP's `gst_rate`. A match can clear a `tax_calculation` discrepancy.

[erp.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/adk_agents/business_validation_agent/erp.py) provides `ErpGateway`. It calls the ERP through `erp-mcp` (not directly), validates responses with pydantic, and maps failures to `ErpError` subtypes (`ERP_TIMEOUT`, `ERP_HTTP_ERROR`, `ERP_MALFORMED_RESPONSE`).

### Shared structure

Each agent package has:

- `schemas.py`: pydantic contracts for inputs and outputs.
- `errors.py`: error hierarchy.
- `runner.py`: standalone helpers that create a fresh `InMemorySessionService` and `Runner` per call. The LangGraph path does **not** use these. They are for direct invocation.
- `__main__.py`: CLI entry point.

---

## How LangGraph and ADK work together

The two frameworks do not share a process or a graph. They meet at the A2A boundary:

```
  agent container (LangGraph)                    translation-agent container (ADK)
  ──────────────────────────────                 ─────────────────────────────────
  graph.py: translate node                       translation_app.py
     └─ a2a_nodes.translate_node_a2a                └─ to_a2a(root_agent=LlmAgent)
          └─ a2a_client.A2AAgentClient ─── HTTP ───►    └─ ADK Runner ─► LiteLlm ─► Bedrock
               (bearer token, JSON text)                     (cache callbacks, output_schema)

  agent container (LangGraph)                    validation-agent container (ADK)
  ──────────────────────────────                 ─────────────────────────────────
  graph.py: validate_business node               validation_app.py
     └─ a2a_nodes.business_validation_node_a2a      └─ to_a2a(root_agent=BaseAgent)
          └─ A2AAgentClient ───────── HTTP ───►          └─ validate_business()
                                                              └─ ErpGateway ─► erp-mcp ─► mock-erp
```

Responsibilities:

- **LangGraph** owns control flow: ordering, the duplicate branch, durable checkpoints, and tracing spans.
- **ADK** owns the agents: model calls, output schemas, callbacks, and deterministic rules. It also supplies the A2A server adapter.
- **A2A** is the contract between them: the agent card, message format, task states, and bearer auth.

The orchestrator uses the `a2a-sdk` client library (`a2a-sdk==0.3.26`) to talk to the agents over HTTP.

---

## MCP tool servers

MCP (Model Context Protocol) exposes tools over SSE. All four servers are built with `mcp_servers/common.build_server` on FastMCP. Each also serves a plain `/health` route for the healthchecks, because `/sse` is an endless stream and cannot be probed.

| Server | Port | Tools | Used by |
|---|---|---|---|
| [extraction_server.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/mcp_servers/extraction_server.py) | 8022 | `extract_document_text`, `parse_invoice_fields` | Pipeline (extract, parse) |
| [erp_server.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/mcp_servers/erp_server.py) | 8020 | `erp_get_purchase_order`, `erp_get_vendor`, `erp_get_sku_details` | Validation agent, chatbot |
| [storage_server.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/mcp_servers/storage_server.py) | 8021 | `check_duplicate_invoice`, `save_invoice_audit_record`, `index_invoice_vectors`, `index_invoice_metadata` | Pipeline (write side) |
| [knowledge_server.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag.mcp_servers.knowledge_server.py) | 8023 | `search_invoice_text`, `get_invoice_record`, `query_invoices`, `get_invoice_discrepancies` | Chatbot (read side) |

Notes:

- **CQRS split.** `storage-mcp` is the write side. `knowledge-mcp` is the read side over the same Postgres and Qdrant stores.
- **ERP proxy.** `erp-mcp` is read-only. It calls mock-ERP with a 5-second timeout. A 404 becomes `None`.
- **Extraction safety.** Document paths must be inside `EXTRACTION_ALLOWED_DIR`.
- **Chunking.** Text is split into 800-character chunks with 150-character overlap before indexing.

[mcp_client.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/mcp_client.py) provides `MCPClient`, a synchronous-looking wrapper. Each `call_tool` runs `asyncio.run` in a fresh thread with a new SSE session. `get_client(url_var)` caches one client per process. The timeout comes from `MCP_TIMEOUT_SECONDS` (default 120). FastMCP's `{"result": ...}` envelope is unwrapped by `_decode_result`.

---

## Chatbot: query agent and RAG graph

The chatbot is served by `POST /query` in [main.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/main.py). It runs in this order:

1. **Input guardrails** (`scan_rag_input`). See [guardrails](#responsible-ai-guardrails).
2. **Query agent** ([query_agent.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag/query_agent.py)). A tool-calling loop on Claude Haiku 4.5 with `bind_tools` over `query_invoices`, `search_invoice_text`, `get_invoice_record`, `get_invoice_discrepancies`, and `erp_get_purchase_order`. It runs at most `MAX_TOOL_STEPS=6` steps and keeps the last `MAX_HISTORY_TURNS=5` turns. Argument errors are returned to the model so it can correct them.
3. **Fallback to RAG.** If the query agent returns `None` (no answer within the step budget), `rag_app.invoke` runs the RAG graph.
4. **Output guardrails** (`scan_rag_output`).

Threads are stored under `rag_chat:{thread_id}`. The prefix exists because LangGraph treats `checkpoint_ns` as a subgraph path, and a bare thread ID raised "Subgraph not found".

### The RAG graph

[rag_graph.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag/rag_graph.py) is a self-reflective LangGraph:

```
retrieve --> augment --> generate --> reflect --(avg score > 0.7)--> finalize --> END
                                          |
                                          +--(retries < 3)--> retrieve (top_k doubles, cap 20)
                                          +--(retries >= 3)--> finalize --> END
```

- **Retrieve** queries Qdrant. `top_k` starts at 4 and doubles on each retry, up to 20.
- **Augment** fences the retrieved chunks with `fence_retrieved_context`, which marks them as inert data. A Langfuse "Context Safety" span records this step.
- **Generate** calls the LLM with the fenced context.
- **Reflect** asks the LLM to score RELEVANCE, GROUNDEDNESS, and CONTEXT_RELEVANCE. The scores are parsed from free text, which is fragile (see [Known limitations](#known-limitations)).

If the average score is at most 0.7 after the final retry, `/query` refuses to answer rather than return an ungrounded answer (`RAG_REFUSAL_THRESHOLD`).

---

## Responsible-AI guardrails

[rag_rai/guards.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag_rai/guards.py) provides these guards:

**Input (`scan_rag_input`):**

1. Empty questions are rejected.
2. Questions over `RAI_MAX_INPUT_TOKENS` (default 512 words) or 2,500 characters are rejected.
3. A regex heuristic catches common injection phrases such as "ignore previous instructions", "system override", and "reveal the system prompt".
4. LLM Guard `Toxicity` scans for abusive language (threshold `RAI_TOXICITY_THRESHOLD`, default 0.5).
5. LLM Guard `PromptInjection` scans for injection (threshold `RAI_PROMPT_INJECTION_THRESHOLD`, default 0.80).

**Context (`fence_retrieved_context`):** Chunks are wrapped in `<retrieved_invoice_context>` and `<invoice_chunk>` tags, with a security instruction that the content is passive text. Chunks are de-duplicated, and any attempt by document text to close or spoof the tags is escaped.

**Output (`scan_rag_output`):**

1. LLM Guard `Toxicity` withholds toxic answers and replaces them with a fixed message.
2. Regex masking hides credit card numbers (keeping the last four digits) and US SSNs.
3. LLM Guard `Sensitive` redacts credit cards and SSNs. It deliberately ignores PERSON and ORG, so vendor names and business identifiers survive.

If an LLM Guard model fails to load, the guard logs a warning and falls back to the regex checks. It does not retry on every request. Toxicity checks fail open when the model is unavailable.

The guards are re-exported through [rag_rai/__init__.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag_rai/__init__.py).

---

## Langfuse tracing

[rag_rai/tracing.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag_rai/tracing.py) wraps the Langfuse Python SDK (`langfuse==4.15.6`). Tracing is optional and off by default.

### Setup

- `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` enable tracing. If either is empty, every tracing call is a no-op.
- `LANGFUSE_HOST` defaults to `https://cloud.langfuse.com`. Compose accepts `LANGFUSE_BASE_URL` as a fallback.
- `get_langfuse_client()` builds one cached client and calls `auth_check()`. If that fails, it logs a warning and tracing stays off until the process restarts.
- `flush_langfuse()` runs on shutdown.

### How it is structured

- **Context variables.** `_trace_active` gates recording, so a span outside a root trace does nothing. `_current_step` holds the innermost open span, so nested spans attach to the right parent.
- **Root traces.**
  - `rag_trace` ("Ask Invoice Assistant") wraps each chat request, with tags `invoice-auditor` and `rag-guardrails`. The Langfuse user and session are both the chat thread ID.
  - `pipeline_trace` ("Process Invoice") wraps each ingested file, with tags `invoice-auditor` and `document-processing`. The user is `triggered_by` and the session is the invoice ID.
  - Both use `propagate_attributes` so the metadata reaches child spans.
- **Node spans.** `traced_node` wraps every LangGraph ingestion node: Duplicate Check (guardrail), Extraction, Field Parsing, Translation, Business Validation (evaluator), Reporting, and Indexing.
- **Chat spans.** Input Guardrails, Output Guardrails, Semantic RAG Graph, Query Agent Execution (agent), Query Agent LLM (generation), Retrieval Node (retriever), Context Safety (guardrail), and Response Delivery (event).
- **Integration spans.** MCP and A2A client calls wrap each send in `trace_step`.
- **LLM usage.** `traced_llm_invoke` and `llm_usage_details` record the model, latency, and token counts.
- **Safety of recorded data.** `sanitize_for_trace` masks PII with `mask_consumer_pii`, truncates to 2,000 characters, and keeps at most 20 list items. It is applied to `input`, `output`, and `status_message` only. Metadata is not sanitized.
- **Error handling.** `trace_step` marks a span as errored and re-raises the exception. `TraceStep.update`, `score`, and `event` swallow SDK errors, so a Langfuse outage never breaks a request.

### Scores

Scores are attached to the trace so they can be filtered in the Langfuse UI:

| Score | Meaning |
|---|---|
| `discrepancy_count` | Number of validation discrepancies |
| `missing_field_count` | Number of missing required fields |
| `translation_confidence` | Translation agent confidence |
| `rag_relevance`, `rag_groundedness`, `rag_context_relevance` | Reflection scores |
| `rag_average_score` | Mean of the three RAG scores |
| `prompt_injection_risk` | LLM Guard injection score on the question |
| `toxicity_risk` | Toxicity score on the question |
| `output_pii_risk` | PII score on the answer |
| `output_toxicity_risk` | Toxicity score on the answer |

---

## Persistence

### Postgres

- **`audit` schema** ([01_init.sql](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/database/01_init.sql), [03_revalidation_history.sql](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/database/03_revalidation_history.sql)):
  - `invoice_audit`: one row per invoice, with a unique `file_checksum`.
  - `invoice_line_items`, `discrepancies`, and `human_feedback`.
  - `revalidation_history`: each revalidation run.
- **`erp` schema** ([02_erp_schema.sql](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/database/02_erp_schema.sql)): six vendors, eleven SKUs (each with `gst_rate` = 10), and six purchase orders with line items. This is the seed data for mock-ERP.
- **`langgraph` schema**: LangGraph checkpoints.

[services/db.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/services/db.py) implements:

- `save_invoice_audit_record`, which upserts the header and, in one transaction, replaces the line items and discrepancies. Re-saving an invoice does not leave stale rows.
- `query_invoices`, which takes ANDed filters with aggregates (list, count, sum, avg, min, max) and `group_by`. Failed invoices are excluded unless requested. Lists are capped at 200 rows and groups at 100.
- `load_state_for_revalidation`, which applies human feedback on top of the extracted fields.

### Qdrant

Collection `invoice_chunks`, cosine distance, vector size 1536. Each point has a fresh UUID. Reindexing deletes existing points by `invoice_id` first, so re-indexing does not duplicate chunks.

### Redis

A disposable cache with no volume, so losing it never loses audit data. Keys:

- `llm:{sha256(prompt)}` for LLM responses.
- `translate:{sha256(text)}` for translations.

Both have a 24-hour TTL.

### Mock ERP

[mock-erp/main.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/mock-erp/main.py) is a FastAPI app over an asyncpg pool (min 1, max 5 connections):

- `GET /vendor/{vendor_id}`
- `GET /sku/{sku_code}`
- `GET /po/{po_number}` (includes `line_items`)
- `GET /health`

### Models

All models are called through Amazon Bedrock Converse in `AWS_REGION` (default `us-east-1`), configured in [llm.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/llm.py):

| Model | Used for |
|---|---|
| Amazon Nova Lite (`llm`) | Field extraction |
| Claude Haiku 4.5 (`rag_llm`) | Chatbot, RAG reflection, RAGAS judge. Translation uses Haiku 4.5 through ADK. |
| Amazon Titan Text Embeddings v1 | Vector embeddings for Qdrant |

---

## Revalidation and human feedback

- **Feedback.** `POST /feedback` records reviewer corrections in `human_feedback`. The corrections are applied when state is reloaded.
- **Revalidation.** `POST /invoices/{id}/revalidate` reruns `validate_business`, `report`, and `index`. It reloads the invoice with `load_state_for_revalidation`, so reviewer corrections count.
  - It runs up to `MAX_REVALIDATION_ITERATIONS` (default 5) times.
  - It stops early if the invoice is auto-approved, or if an iteration produces the same outcome as the previous one.
  - It keeps only the editable header discrepancies. Old Qdrant chunks are deleted before reindexing.
  - Each run is written to `revalidation_history`.
  - If the A2A validation call fails, the endpoint returns `502`.

---

## Streamlit UI

[streamlit-ui/app.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/streamlit-ui/app.py) provides these tabs:

| Tab | File | Data source |
|---|---|---|
| Dashboard | [dashboard.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/streamlit-ui/tabs/dashboard.py) | Postgres ([lib/db.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/streamlit-ui/lib/db.py)) |
| Invoices | [invoices.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/streamlit-ui/tabs/invoices.py) | Postgres |
| Review | [review.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/streamlit-ui/tabs/review.py) | Postgres, plus `/feedback` and `/invoices/{id}/revalidate` |
| Chatbot | [chatbot.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/streamlit-ui/tabs/chatbot.py) | `/query` and `/chat/{id}/history` |
| Audit trail | [audit_trail.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/streamlit-ui/tabs/audit_trail.py) | Postgres and `data/reports` |
| RAG eval | [rag_eval.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/streamlit-ui/tabs/rag_eval.py) | `agent/rag/eval/results` (read-only) |

[lib/api_client.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/streamlit-ui/lib/api_client.py) wraps calls to the agent. Every call returns a dict with an `ok` field, so the UI can show errors without raising. Timeouts are 120 s for revalidation and 60 s for `/query`.

The chatbot stores the thread ID in the URL query parameters. Refreshing the page rehydrates the history from `/chat/{id}/history`, and each answer shows its mode and confidence.

The reports and RAG results directories are mounted read-only into the UI container. The `agent` service is the only writer.

---

## Offline RAG evaluation (RAGAS)

[agent/rag/eval/run_ragas_eval.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag/eval/run_ragas_eval.py) scores the RAG pipeline with RAGAS metrics: Faithfulness, AnswerRelevancy, ContextPrecision, and ContextRecall.

- It runs retrieve, augment, and generate once for each question. There is no retry loop, so the scores reflect the first attempt.
- The project's Bedrock models are used as the judge and the embedder.
- [eval/build_dataset.py](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/agent/rag/eval/build_dataset.py) is also in the eval package.

Run it inside the agent container:

```bash
docker compose exec agent python -m rag.eval.run_ragas_eval --limit 15
```

Results are written to `agent/rag/eval/results/` and shown in the RAG eval tab.

---

## Configuration

### Environment variables

Set these in a `.env` file at the repository root. Compose reads it automatically. Do not commit real values. Use [.env.example](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/.env.example) as the template.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | yes | none | Database credentials |
| `POSTGRES_PORT`, `REDIS_PORT`, `QDRANT_PORT` | no | 5432, 6379, 6333 | Host port mappings |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` | yes | region `us-east-1` | Bedrock access |
| `A2A_AUTH_TOKEN` | yes | none | Bearer token shared by the orchestrator and both A2A agents. Compose fails if it is missing. |
| `A2A_TIMEOUT_SECONDS` | no | 120 | A2A call timeout |
| `A2A_MAX_RETRIES` | no | 2 | Retries for unavailable A2A agents |
| `MCP_TIMEOUT_SECONDS` | no | 120 | MCP call timeout |
| `MAX_REVALIDATION_ITERATIONS` | no | 5 | Revalidation loop bound |
| `RAI_MAX_INPUT_TOKENS` | no | 512 | Chat input length limit |
| `RAI_TOXICITY_THRESHOLD` | no | 0.5 | Toxicity threshold |
| `RAI_PROMPT_INJECTION_THRESHOLD` | no | 0.80 | Prompt-injection threshold |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | no | empty | Enable Langfuse tracing when both are set |
| `LANGFUSE_HOST` (or `LANGFUSE_BASE_URL`) | no | `https://cloud.langfuse.com` | Langfuse server URL |

Service-to-service URLs (`TRANSLATION_AGENT_URL`, `VALIDATION_AGENT_URL`, `ERP_MCP_URL`, and so on) and database hosts are set in `compose.yaml` and should not need changing.

### Config files

- [configs/rules.yaml](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/configs/rules.yaml): validation tolerances (total 0.01, tax 0.02, unit price 0.05, quantity 0.0) and accepted currencies (USD, EUR, INR, GBP).
- [configs/persona.yaml](/home/labuser/final_proj/aug26-sp1-l1-fa4-proj-group-45/configs/persona.yaml): the translation agent's persona.

---

## Running the project

### Prerequisites

- Docker and Docker Compose.
- AWS credentials with Bedrock access to Nova Lite, Claude Haiku 4.5, and Titan embeddings in your region.
- Optional: a Langfuse project (public and secret keys).

### Steps

From a clean checkout, run the following from the repository root:

```bash
# 1. Create the environment file from the committed template
cp .env.example .env

# 2. Edit .env and set the required credentials
#    - POSTGRES_PASSWORD
#    - AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY
#    - A2A_AUTH_TOKEN (use a long, random value)

# 3. Build and start the stack in the background
docker compose up --build -d

# 4. Check that the services are healthy
docker compose ps
curl http://localhost:8000/health

# 5. Open the UI and the API
#    UI:  http://localhost:8501
#    API: http://localhost:8000/docs

# 6. Process an invoice: copy a document into the watched folder
cp sample_invoice.pdf data/incoming/
```

The `.env` file is ignored by Git and must not be committed. Compose reads it
automatically from the repository root. Keep `A2A_AUTH_TOKEN` identical for the
orchestrator and A2A agents; the provided template sets it as a shared value.

The first start is slow. LLM Guard downloads about 1.5 GB of models into the `hf_cache` volume, and Postgres seeds the ERP and audit schemas on first boot.

Result files are written to `data/reports/{invoice_id}.json` and `.html`.

---

## API reference

Served by the `agent` service on port 8000. Interactive docs are at `/docs` (FastAPI default).

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/invoices/{invoice_id}/revalidate` | Rerun validation, report, and indexing (up to `MAX_REVALIDATION_ITERATIONS`). Returns `502` if the validation agent fails. |
| POST | `/feedback` | Record a reviewer correction |
| POST | `/query` | Ask a question about the corpus. Request and response fields are defined in `main.py`. |
| GET | `/chat/{thread_id}/history` | Chat history for a thread (used to rehydrate the UI) |

Agent-to-agent endpoints (internal only, not published to the host):

| Service | Path | Auth |
|---|---|---|
| `translation-agent` | `/.well-known/agent-card.json` and the A2A JSON-RPC endpoint | The card is public. RPC calls require the bearer token. |
| `validation-agent` | `/.well-known/agent-card.json` and the A2A JSON-RPC endpoint | The card is public. RPC calls require the bearer token. |

MCP servers expose SSE at `/sse` and a plain `/health` route. Their auth is not documented in this project.

---

## Known limitations

- **Serial ingestion.** The monitor processes one file at a time, and A2A calls block that thread. Throughput is limited to one invoice at a time.
- **Brittle reflection parsing.** The RAG reflection step parses RELEVANCE, GROUNDEDNESS, and CONTEXT_RELEVANCE from free-text LLM output. A malformed reply can give a misleading score.
- **Tax fallback.** The tax-inclusive fallback uses a flat 10%. It is not checked against each SKU's `gst_rate`.
- **Untyped A2A validation input.** The validation server declares `application/json` input, but the client sends JSON as a text part. It works, but it is not a typed payload.
- **Unverified embedding size.** The Qdrant vector size (1536) matches Titan Text Embeddings v1, but this has not been checked against the live model.
- **Unverified Langfuse SDK calls.** The method names used in `tracing.py` (`start_as_current_observation`, `propagate_attributes`, `score_trace`, `create_event`) were not checked against the installed `langfuse==4.15.6` package. Span nesting also depends on context variables surviving LangGraph's execution, which has not been verified. `auth_check()` makes a network call on first use.
- **Ingestion node modules.** The implementations in `agent/nodes/` are described only from how they are called and from the git history. Read those files directly for exact behavior.
- **No automated tests in the tree.** No test files are tracked. The RAGAS evaluation is the only automated quality measure.
- **Mock ERP.** It is a mock backed by seed data, not a real ERP integration.
- **Local model downloads.** LLM Guard needs about 1.5 GB of models on first start. If the download fails, guardrails fall back to regex and heuristic checks only.
# capstone_fa4
