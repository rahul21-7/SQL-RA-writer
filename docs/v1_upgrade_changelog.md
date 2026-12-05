# v1.0 Production & Online-Agent Upgrade Guide

This document details every architectural upgrade, bug fix, security guardrail, test suite, and deployment artifact introduced in the `prod-ready-online-agent` (v1.0) branch, while preserving 100% backwards compatibility with the original local Unsloth/ORPO pipeline.

---

## Summary of Changes

### 1. Unified Configuration (`internal/config/config.go`, `.env.example`, `config.example.json`)
- Supports both `config.json` and environment variable overrides (`DB_*`, `LLM_*`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `AGENT_*`, `EMBEDDING_*`, `PORT`, `API_AUTH_TOKEN`, `OPEN_BROWSER`).
- Auto-resolves `LLM_PROVIDER` (`auto`, `openai`, `gemini`, `anthropic`, `local`) based on configured API keys and URLs, falling back to `local` (`http://localhost:8000/v1`) when no cloud API key is set.
- Defaults database configuration to local SQLite (`forge.db`) if neither `config.json` nor `DB_DRIVER`/`DB_DSN` is present.

### 2. Multi-Provider LLM Client & Tool-Calling Agent (`internal/agent/`)
- **`provider.go`**:
  - `Provider` interface abstracting chat completions and native tool calling.
  - `OpenAICompatProvider`: Supports OpenAI, OpenRouter, Groq, Together, vLLM, Ollama, and the local Python inference server (`/v1/chat/completions` with automatic `/v1/completions` fallback for legacy local servers), with `Authorization: Bearer` headers and exponential-backoff retries on HTTP `429`/`5xx`.
  - `GeminiProvider`: Native Google Gemini `generateContent` REST client with `x-goog-api-key` and native `functionDeclarations` / `functionCall` / `functionResponse` mapping.
  - `AnthropicProvider`: Native Anthropic `/v1/messages` client with `x-api-key` and native `tools` / `tool_use` / `tool_result` mapping.
- **`tools.go` & `agent.go`**:
  - Bounded tool-calling loop (`AGENT_MAX_STEPS`, default `5`) giving online models 4 read-only tools:
    1. `list_tables` — lists all tables in the connected DB.
    2. `get_table_schema` — inspects columns, types, PKs, and FKs for specific tables.
    3. `sample_column_values` — retrieves up to 10 distinct non-null values from a schema-whitelisted table/column.
    4. `validate_ra` — strictly parses candidate RA via `algebra.ParseRAStrict`, validates read-only SQL safety, and runs `EXPLAIN` against the live DB so the model self-corrects errors before replying.
  - Preserves `PredictRA(...)` and legacy Alpaca single-shot prompt formatting when `LLM_PROVIDER=local` and `AGENT_ENABLE_TOOLS=false`.

### 3. Hybrid Schema Retrieval (`internal/retrieval/retriever.go`)
- Replaces blind full-schema prompt dumps on large databases with `RetrieveTables(ctx, question, schema, topK)`:
  - Tokenizes snake_case/camelCase identifiers and ranks tables using BM25-style scoring.
  - Optional semantic embedding cosine similarity via any OpenAI-compatible `/embeddings` endpoint (`EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`) with in-memory caching.
  - Performs **1-hop Foreign Key graph expansion** (both outgoing and incoming FKs) so join target tables are always included.

### 4. Extended Relational Algebra Compiler & Bug Fixes (`internal/algebra/`)
- Added AST & compiler support for:
  - `Distinct (δ)`, `Sort (τ -> ORDER BY)`, `Limit (λ -> LIMIT)`, `Rename (ρ -> AS)`, `SetOp (∪, ∩, −)`, and `HAVING` inside `Aggregate (γ)`.
- Fixed critical bugs from v0:
  - Fixed UTF-8 multi-byte rune slicing bug (`opIdx + utf8.RuneLen(op)` instead of `opIdx + 1`) when parsing `π`, `σ`, `γ`, etc.
  - Preserved quoted string literals (`'Alabama'`), `%`, `+`, `-`, `/`, and SQL operators inside `cleanHeader`.
  - Stripped Spider-style `T1.`/`T2.` aliases consistently across `Projection`, `Selection`, `Join`, `Aggregate`, and `Sort` while leaving string literals untouched.
  - Deterministic unique subquery aliases (`sub`, `sub2`, ...) during translation.
  - Added `ParseRAStrict` returning descriptive syntax errors while preserving `ParseRA`.

### 5. Database Pooling, Rich Introspection & Read-Only Guardrails (`internal/db/`)
- **`store.go`**: Pooled `*sql.DB` lifecycle (`NewStore`), TTL-cached schema introspection, query timeouts (`context.WithTimeout`), row count capping (`DB_MAX_ROWS`), and `[]byte` → `string` normalization for clean JSON output.
- **`guard.go`**:
  - `ValidateReadOnlySQL`: strips comments and string literals, blocks stacked statements (`;`), permits only `SELECT` / `WITH ... SELECT`, and rejects DDL/DML/admin keywords (`DROP`, `DELETE`, `INSERT`, `UPDATE`, `ALTER`, `ATTACH`, `PRAGMA`, etc.).
  - `QuoteIdentifier`: strict identifier validation & dialect quoting to prevent SQL injection during introspection and value sampling.
- **`introspect.go`**: Extracts column data types, Primary Keys, and Foreign Keys for PostgreSQL, MySQL, and SQLite.
- **`seed.go`**: Added MySQL and SQLite support alongside PostgreSQL.

### 6. Production HTTP Server, Thread-Safe Feedback & UI (`internal/server/`, `internal/feedback/`, `main.go`, `static/`)
- **`internal/feedback/store.go`**: Mutex-protected JSONL persistence compatible with `python/train_rl.py`, plus `Stats()` accuracy calculation.
- **`internal/server/server.go`**:
  - Structured JSON logging (`log/slog`), panic recovery, 1MB body limits, CORS, optional `API_AUTH_TOKEN` Bearer auth on `/api/*`, `/healthz` and `/readyz` probes, and graceful `SIGINT`/`SIGTERM` shutdown.
  - Browser auto-launch is now disabled by default (`OPEN_BROWSER=false` / `--no-browser`) for headless/container environments.
- **`static/`**: Fixed XSS via safe DOM rendering (`textContent`), wired live `/healthz` provider badge, `/api/stats` accuracy readout, dialect badge, and the **Agent Trace & Retrieval** panel.

### 7. Python Serving, Data Prep & Tests (`python/`, `internal/**/*_test.go`)
- Upgraded `python/server.py` to FastAPI + Uvicorn (with Flask fallback), `/healthz`, optional `LOCAL_API_KEY` auth, and thread-locked inference.
- Updated `python/prepare_data.py` to preserve `JOIN ... ON`, `DISTINCT`, `ORDER BY`, `LIMIT`, and `HAVING` (fixing `sqlglot`'s `from_` lookup and resolving table aliases), and align schema formatting (`Table X: (col1, col2)`).
- Unified `BASE_MODEL` env overrides across `merge_adapters.py` and `train_rl.py`.
- Added Go unit & integration tests across `config`, `algebra`, `db`, `retrieval`, `agent`, `feedback`, and `server`, plus `pytest` tests in `python/tests/test_ra_pipeline.py`.
- Added `Dockerfile`, `docker-compose.yml`, and `.github/workflows/ci.yml`.

---

## HTTP API Reference (v1.0)

| Endpoint | Method | Auth (if `API_AUTH_TOKEN` set) | Purpose |
| :--- | :--- | :--- | :--- |
| `/healthz` | `GET` | Open | Liveness check + active LLM provider/model info |
| `/readyz` | `GET` | Open | Database readiness ping (`200` ready / `503` degraded) |
| `/api/schema` | `GET` | Bearer token | Full schema (`?q=<question>` returns top-K retrieved tables) |
| `/api/query` | `POST` | Bearer token | Runs retrieval + agent tool loop + RA→SQL compilation |
| `/api/execute` | `POST` | Bearer token | Executes read-only SQL (`SELECT`/`WITH`) with timeout & row cap |
| `/api/seed` | `POST` | Bearer token | Seeds sample `departments` & `employees` tables & clears cache |
| `/api/feedback` | `POST` | Bearer token | Appends ORPO rating (`0`/`1`/`2`) to `feedback_log.jsonl` |
| `/api/stats` | `GET` | Bearer token | Returns aggregated feedback counts and accuracy percentage |
| `/api/benchmarks` | `GET` | Bearer token | Serves `results_qwen.json` and `results_llama.json` if present |

---

## What Documentation to Maintain Going Forward

Whenever you modify the project, keep these specific files in sync:

1. **`README.md`** — Update Quick Start commands, supported providers, configuration table, and test instructions whenever setup steps or CLI flags change.
2. **`.env.example` & `config.example.json`** — Whenever you add or rename a field in `internal/config/config.go`, mirror it in both example config files.
3. **`docs/architecture_guide.md`** — Update the package breakdown and endpoint list whenever you add a new Go package, HTTP route, or Python training script.
4. **`docs/v1_upgrade_changelog.md` (or a `CHANGELOG.md`)** — Record major feature changes, breaking config changes, and bug fixes per release/PR.
5. **RA Grammar Sync (`internal/algebra/` + `python/prepare_data.py` + `python/eval.py`)** — Whenever you add or change an RA symbol (`π`, `σ`, `γ`, `⨝`, `δ`, `τ`, `λ`, `ρ`, `∪`, `∩`, `−`), update both the Go parser/translator and the Python `prepare_data.py` / `eval.py` scripts plus their unit tests (`internal/algebra/algebra_test.go` and `python/tests/test_ra_pipeline.py`).
