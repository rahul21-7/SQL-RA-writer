# The SQL Forge: NL to Relational Algebra Pipeline (v1.0)

An end-to-end framework for translating Natural Language questions into mathematically precise Relational Algebra (RA), compiling it to SQL, and safely executing queries against live databases.

v1.0 preserves the original **local Unsloth/ORPO fine-tuning pipeline** while adding **online LLM API support (OpenAI, Gemini, Anthropic, OpenRouter/Groq)**, a **tool-calling verification agent**, **hybrid schema retrieval**, **read-only SQL guardrails**, **Docker/CI**, and **automated tests**.

---

## Key Features

- **Online API or Local Models**: Use OpenAI, Google Gemini, Anthropic Claude, OpenRouter, Groq, Ollama, or the fine-tuned local Python server via `LLM_PROVIDER` + API keys—no local GPU required.
- **Tool-Calling Verification Agent**: Bounded multi-step loop (`list_tables`, `get_table_schema`, `sample_column_values`, `validate_ra`) that dry-runs `EXPLAIN` against the live DB to catch and self-correct bad columns or syntax before answering.
- **Hybrid Schema Retrieval**: Ranks relevant tables with BM25 lexical matching, optional semantic embeddings (`/embeddings`), and 1-hop Foreign Key graph expansion.
- **Extended Relational Algebra Compiler**: Supports Projection (`π`), Selection (`σ`), Join (`⨝` / `⨝_{cond}`), Aggregation + `HAVING` (`γ`), Distinct (`δ`), Sort (`τ`), Limit (`λ`), Rename (`ρ`), and Set Operations (`∪`, `∩`, `−`).
- **Production Guardrails**: Read-only SQL AST/keyword validation (`SELECT`/`WITH` only), query timeouts, row limits, pooled DB connections, `/healthz` & `/readyz`, optional Bearer auth, and graceful shutdown.
- **Local Training & ORPO RLHF Retained**: Full support for Spider data preparation, QLoRA SFT (`python/train.py`), Frozen-Layer ORPO alignment (`python/train_rl.py`), and FastAPI/Uvicorn local serving (`python/server.py`).
- **Cinematic Web Interface**: Three.js 3D Data Core + GSAP animations + live Agent Trace & Schema panels.

---

## Quick Start (Online API Mode — Recommended)

### 1. Prerequisites
- **Go** `1.21+` (or **Docker**)
- Optional: **PostgreSQL** or **MySQL** (defaults to local SQLite `forge.db` with zero setup)

### 2. Configure Environment
Copy `.env.example` to `.env` (or `config.example.json` to `config.json`) and set an API key:
```bash
export LLM_PROVIDER=openai          # openai | gemini | anthropic | local | auto
export OPENAI_API_KEY=sk-...        # or GEMINI_API_KEY / ANTHROPIC_API_KEY
export DB_DRIVER=sqlite             # sqlite | postgres | mysql
export DB_DSN=forge.db
```

### 3. Run the Server
```bash
go run . web --port 8080
```
Open `http://localhost:8080`, click **SEED SAMPLE DB** to populate sample `departments` & `employees` tables, and ask a natural-language question.

Or run via Docker Compose (App + PostgreSQL):
```bash
cp .env.example .env
# Add your API key in .env
docker compose up --build
```

---

## Quick Start (Local Fine-Tuned Model Mode)

1. Install Python dependencies (`pip install -r requirements.txt` or `setup.bat` on Windows).
2. Prepare Spider RA data, train, and merge adapters:
   ```bash
   python python/prepare_data.py
   python python/train.py
   python python/merge_adapters.py
   ```
3. Start the FastAPI/Uvicorn local inference server on `:8000`:
   ```bash
   python python/server.py
   ```
4. Start the Go backend with `LLM_PROVIDER=local`:
   ```bash
   LLM_PROVIDER=local AGENT_ENABLE_TOOLS=false go run . web
   ```

---

## Running Tests

```bash
# Go unit & integration tests (uses in-memory SQLite + mocked HTTP LLM servers)
go test -race -v ./...

# Python pipeline tests
pytest -v python/tests
```

---

## Offline Evaluation Results (`Llama-3.2-1B` on Spider 50-Query Slice)

Measured on `unsloth/Llama-3.2-1B-bnb-4bit` (`python/eval.py --n 50`) comparing the heuristic baseline, single-shot RA inference (`/v1/completions`), and the LangGraph `StateGraph` + `sqlglot` + SQLite `EXPLAIN QUERY PLAN` verification loop (`/v1/agent/query`):

| Run / Configuration | Mode | Exact Match | SQL Executed | Schema Conformance | Strict SQL Parse | RA Valid |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `SELECT *` Heuristic | Dummy baseline | `0.0%` (`0/50`) | `100.0%`* | `0.0%` | `100.0%`* | `0.0%` |
| `v1` (300 steps, pre-alignment) | Single-Shot / LangGraph | `10.0%` / `12.0%` | `54.0%` / `54.0%` | `52.0%` / `54.0%` | — | `98.0%` / `84.0%` |
| `v2` (300 steps + aligned prompt/stop) | Single-Shot | `16.0%` (`8/50`) | `52.0%` | `50.0%` | `84.0%` | `94.0%` |
| `v2` (300 steps + aligned prompt/stop) | LangGraph (`--graph`) | `22.0%` (`11/50`) | `66.0%` | `64.0%` | `98.0%` | `100.0%` |
| **`v3` (Response-Only Loss, `r=16`, 800 steps)** | **Single-Shot** | **`38.0%` (`19/50`)** | **`86.0%`** | **`84.0%`** | **`92.0%`** | **`92.0%`** |
| **`v3` (Response-Only Loss, `r=16`, 800 steps)** | **LangGraph (`--graph`)** | **`38.0%` (`19/50`)** | **`88.0%`** | **`86.0%`** | **`94.0%`** | **`94.0%`** |

*\*The `SELECT *` heuristic extracts the first table name from `gold_sql` via regex (`0.0%` schema conformance, `0/50` exact match). `v1` parse rate was excluded because pre-fix leaf parsing coerced non-RA strings into `SELECT * FROM <text>`.*

Key takeaways from the ablation:
- **Response-only `-100` loss masking (`python/train.py`)**: Masking instruction/schema prompt tokens eliminated multi-epoch schema memorization (whereas scaling naive full-sequence SFT to 1,000 steps overfit and regressed to `8.0%`), lowering held-out `eval_loss` (`346` val queries) monotonically from **`0.2865` (step 100) → `0.1002` (step 800)** and lifting 1B Exact Match from **`10% → 38%`**.
- **Structured decoding (`repetition_penalty=1.0` in `python/server.py`)**: Stopped penalizing repeated table/column identifiers inside joins and projections, pushing SQL execution rate to **`86%–88%`** and schema conformance to **`84%–86%`**.
- **LangGraph repair loop (`python/graph_pipeline.py`)**: Consistently improved syntax parse rate (`92% → 94%` in `v3`, `84% → 98%` in `v2`), schema conformance (`84% → 86%` in `v3`, `50% → 64%` in `v2`), and execution success (`86% → 88%` in `v3`, `52% → 66%` in `v2`). For databases exceeding 4 tables, `--prune-schema` applies Python BM25 + 1-hop FK selection matching Go's production retriever.

---

## Online Evaluation Results (`gemini-3.5-flash-lite` + Go Tool Loop on Spider 20-Query Slice)

Measured via `python python/eval.py --online --n 20` against Go `POST /api/query` (`AGENT_ENABLE_TOOLS=true`) with inline Spider schema passthrough and Spider `.sqlite` execution verification:

| Run / Pacing | Provider & Mode | Exact Match | SQL Executed | Schema Conformance | SQL Generated | RA Valid |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `--delay 1.5` | `gemini-3.5-flash-lite` + 4 Go Tools | `40.0%` (`8/20`) | `40.0%` | `40.0%` | `40.0%` | `40.0%` |
| **`--delay 5.0`** | **`gemini-3.5-flash-lite` + 4 Go Tools** | **`55.0%` (`11/20`)** | **`55.0%`** | **`55.0%`** | **`65.0%` (`13/20`)** | **`65.0%`** |

Key takeaways from Online evaluation:
- **100% precision on executable outputs (`11/11` in `--delay 5.0`, `8/8` in `--delay 1.5`)**: Every query that compiled into valid SQL and ran on SQLite returned Spider's exact gold result (`0` silent wrong-answer `x` outputs).
- **Gemini 3 `thoughtSignature` pass-through (`internal/agent/provider.go`)**: Preserving `thoughtSignature` on `functionCall` parts enabled multi-turn `validate_ra` tool verification on Gemini 3 (`gemini-3.5-flash-lite`), which otherwise fails Turn 2 with HTTP `400`.
- **Isolated schema passthrough (`internal/server/server.go`, `internal/agent/agent.go`)**: Accepting `schema` in `POST /api/query` parses Spider table/column catalogs dynamically (`parseSchemaPrompt`) so Go BM25 retrieval and tool schemas evaluate against the target Spider database without colliding with `forge.db`.
- **Rate-limit pacing & remaining gaps**: Increasing `--delay` from `1.5s` to `5.0s` recovered `+5` queries (`40% → 55%`) by reducing Gemini free-tier `429` burst throttles (~`1040ms` failed retries). The remaining `7` `?` misses and `2` `!` SQLite execution misses came from residual `429` bursts and Spider constructs outside the ~10-operator RA subset (`NOT IN` subqueries, `INTERSECT`, `COUNT(DISTINCT)`, and `ORDER BY count(*)` / table-qualified `HAVING` when per-DB `EXPLAIN` is skipped in inline-schema mode).

See **[Engineering Decisions & Accuracy Analysis](docs/architecture_decisions.md)** for full architectural trade-offs across offline and online modes.

---

## Key Configuration Variables

See [`.env.example`](.env.example) and [`config.example.json`](config.example.json) for all options:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `auto` | `openai`, `gemini`, `anthropic`, `local`, or `auto` |
| `LLM_API_KEY` | `""` | API key (or set `OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY`) |
| `LLM_BASE_URL` | provider default | Custom OpenAI-compatible URL (OpenRouter, Groq, Ollama, vLLM, etc.) |
| `LLM_MODEL` | provider default | Model name (e.g., `gpt-4o-mini`, `gemini-3.5-flash-lite`, `claude-sonnet-4-20250514`) |
| `AGENT_ENABLE_TOOLS` | `true` | Enables multi-step schema/value lookup & `EXPLAIN` verification |
| `DB_DRIVER` / `DB_DSN` | `sqlite` / `forge.db` | Database driver (`sqlite`, `postgres`, `mysql`) and connection string |
| `DB_ALLOW_WRITE` | `false` | Keeps `/api/execute` strictly read-only (`SELECT`/`WITH` only) |
| `API_AUTH_TOKEN` | `""` | Optional Bearer token required on `/api/*` endpoints |

---

## Documentation
- [Architecture Guide](docs/architecture_guide.md) — System architecture, packages, and ML concepts
- [Engineering Decisions & Accuracy Analysis](docs/architecture_decisions.md) — ADRs comparing offline vs. online accuracy, retrieval choices, Gemini 3 fixes, and Spider error breakdown
- [v1.0 Upgrade & Maintenance Guide](docs/v1_upgrade_changelog.md) — Full list of v1.0 changes, API reference, and what docs to keep updated
- [Model Evaluation Guide](docs/evaluation_guide.md) — Spider dataset benchmarking instructions
