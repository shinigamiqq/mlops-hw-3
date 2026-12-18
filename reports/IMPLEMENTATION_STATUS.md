# Implementation and verification status

This file records what can be verified from the delivered source tree. It deliberately does not invent live model, latency, throughput, or cost measurements.

## Implemented in source

- FastAPI support API with SSE (`start`, `status`, `token`, `done`, `error`), persistent conversations, per-session in-process serialization, global admission semaphore, request timeout and cancellation trace events.
- DeepSeek streaming via OpenAI-compatible API with bounded output, approximate input-token preflight, retry only while establishing a stream (no replay after partial output), optional usage and cost capture.
- Tool schemas and validation for knowledge search, account, service status, ticket lookup, ticket proposal preparation, ticket creation, and explicit memory CRUD.
- Tenant/owner-scoped domain API; ticket lookup checks tenant and owner/operator role.
- Proposal preparation, revision hashing, explicit owner confirmation, revision invalidation on edit, stable proposal-scoped idempotency key and replay-safe ticket creation.
- PostgreSQL-backed memory with versioned tombstones and Qdrant semantic index; every vector result is revalidated against current owner/id/version/deleted state in PostgreSQL.
- RAG filters current versions and access scopes in Qdrant and rechecks them against PostgreSQL; retrieval metadata and scores are traced.
- OpenTelemetry FastAPI instrumentation and OTLP export to Jaeger; application events and usage records persist in PostgreSQL.
- Baseline/candidate YAML configuration. The only parameter change between them is `rag.top_k` (5 → 8).
- 12 additional custom scenarios in `data/cases_custom.jsonl`, scripts for evaluation, load tests, trace export, and memory-index rebuild.

## Checks performed while preparing this archive

| Check | Result |
|---|---|
| `python -m compileall -q app nimbus_service scripts tests tools` | Passed |
| `python tools/validate_data.py` | Passed: 27 source documents, 22 current documents, 4 identities, 48 supplied scenarios, 12 custom scenarios |
| Baseline/candidate config diff | Exactly one parameter differs: `rag.top_k`, 5 vs 8 (version/name metadata excluded) |
| Docker Compose / live services | Not run in this execution environment; Docker CLI is unavailable |
| Full pytest suite | Not run here; this execution environment does not have the project runtime dependencies (`asyncpg`, `openai`, `qdrant-client`, `sentence-transformers`) installed |
| Real-LLM evaluation and 1/4/8 concurrency runs | Not run; requires a running Docker stack and the user's own DeepSeek API key/quota |

## Required final verification on the target machine

After creating `.env` from `.env.example` and setting `DEEPSEEK_API_KEY` locally, run the commands in `README.md`: `docker compose up -d --build`, `make index`, `make test`, then the baseline and candidate evaluation runs and load tests at concurrency 1, 4, and 8. Save the generated JSONL/JSON artifacts under `reports/` and use them to complete `REPORT_TEMPLATE.md`.

The eval runner records automated facts, sources, tools, retrieved documents, proposal/ticket IDs, and traces. Free-form expected/forbidden effects still require manual review against the database and traces. The `restart_application` case step is intentionally marked as manual by the runner; it does not restart Docker from inside the evaluation process.
