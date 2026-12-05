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

## Documentation
- [Architecture Guide](docs/architecture_guide.md)
- [v1.0 Upgrade & API Changelog](docs/v1_upgrade_changelog.md)
- [Model Evaluation Guide](docs/evaluation_guide.md)
