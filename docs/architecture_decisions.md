# Architecture Decisions & Evaluation Analysis

This document records the core engineering decisions behind `SQL-RA-writer` and summarizes how each architectural choice affected measured Spider benchmark accuracy across **Offline (`Llama-3.2-1B`)** and **Online (`gemini-3.5-flash-lite`)** modes.

---

## 1. Benchmark Summary: Offline vs. Online

| Track | System / Config | Dataset Slice | Exact Match | SQL Executed | Schema Conformance | Parse / RA Valid |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `SELECT *` Heuristic | 50 Spider | `0.0%` (`0/50`) | `100.0%`* | `0.0%` | `100.0%`* / `0.0%` |
| **Offline `v1`** | Pre-alignment QLoRA (300 steps) | 50 Spider | `10.0%` / `12.0%` | `54.0%` | `52.0%` / `54.0%` | — |
| **Offline `v2`** | Aligned Prompt/Stop — Single vs. `--graph` | 50 Spider | `16.0%` → `22.0%` | `52.0%` → `66.0%` | `50.0%` → `64.0%` | `84.0%` → `98.0%` |
| **Offline `v3`** | `-100` Response-Only Mask + `rep_pen=1.0` — Single | 50 Spider | `38.0%` (`19/50`) | `86.0%` | `84.0%` | `92.0%` |
| **Offline `v3`** | `-100` Response-Only Mask + `rep_pen=1.0` — **`--graph`** | 50 Spider | **`38.0%` (`19/50`)** | **`88.0%`** | **`86.0%`** | **`94.0%`** |
| **Online (Burst)** | `gemini-3.5-flash-lite` + 4 Go Tools (`--delay 1.5`) | 20 Spider | `40.0%` (`8/20`) | `40.0%` | `40.0%` | `40.0%` |
| **Online (Paced)** | **`gemini-3.5-flash-lite` + 4 Go Tools (`--delay 5.0`)** | 20 Spider | **`55.0%` (`11/20`)** | **`55.0%`** | **`55.0%`** | **`65.0%`** |

*\*The dummy `SELECT *` baseline extracts the first table from `gold_sql` via regex (`0.0%` exact match).*

---

## 2. Key Architectural Decisions (ADRs)

### ADR 1: Relational Algebra Intermediate Representation (`π, σ, γ, ⨝, ...`)
* **Decision:** Have the LLM output extended Relational Algebra (`internal/algebra/`) rather than raw SQL, then deterministically parse (`ParseRAStrict`) and compile to SQL (`ToSQL`).
* **Why:**
  1. Shrinks the generation grammar to ~10 structural operators with zero `DROP`/`DELETE`/`ALTER`/`PRAGMA` syntax.
  2. Guarantees SQL compilation is deterministic once RA parses cleanly, paired with AST/keyword read-only checks (`internal/db/guard.go`).
* **Observed Impact:** In Online `--delay 5.0`, **11 / 11 (100%)** of queries that executed on SQLite matched Spider's gold result set (`0` silent wrong-answer `x` outputs).
* **Trade-off:** SQL patterns not directly covered by the 10-operator RA subset (`NOT IN (SELECT ...)`, `INTERSECT` + multi-joins, complex `ORDER BY count(*)`) remain harder to express in a single RA tree.

### ADR 2: Schema-Only Hybrid Retrieval (`BM25 + 1-Hop FK`) Instead of Row-Chunking RAG
* **Decision:** Retrieve only relevant table schemas (`internal/retrieval/retriever.go`: `BM25 k1=1.5, b=0.75` over `snake_case`/`camelCase` tokens + optional `/embeddings` cosine blend + **1-hop incoming/outgoing Foreign Keys**). Never chunk or vectorize database rows.
* **Why:** Chunking individual rows breaks full-table aggregations (`COUNT`, `AVG`, `SUM`, `GROUP BY`). Meanwhile, loading a separate neural embedding model offline competes with `Llama-3.2-1B` for GPU VRAM, whereas lexical BM25 + FK graph expansion runs in `<1ms` and preserves intermediate join tables.

### ADR 3: Split Agent Architecture — Offline Python LangGraph vs. Online Native Go Tool Loop
* **Decision:**
  * **Offline (`LLM_PROVIDER=local`):** Go delegates to Python FastAPI (`POST /v1/agent/query`) running a deterministic LangGraph `StateGraph` (`analyze_and_route` → `generate_ra` via nested LangChain LCEL → `validate_ra_syntax` → `validate_schema_and_sqlite`) with conditional repair edges (`max_attempts` = 2 simple / 3 complex).
  * **Online (`openai` / `gemini` / `anthropic`):** Go bypasses Python completely and executes an in-process 5-step tool loop (`list_tables`, `get_table_schema`, `sample_column_values`, `validate_ra`) directly alongside `*db.Store` and `guard.go`.
* **Why:** Small 1B local models cannot reliably emit structured ReAct tool-calling JSON, so LangGraph enforces the validation/repair loop programmatically; frontier cloud models drive native function calling cleanly without Python IPC overhead.
* **Gemini 3 Protocol Decision (`internal/agent/provider.go`):** Reasoning Gemini models (`gemini-3.5-flash-lite`) attach an opaque `thoughtSignature` to `functionCall` parts and return HTTP `400` if omitted on subsequent turns. `ToolCall.ThoughtSignature` round-trips this field verbatim, `"thought": true` internal blocks are excluded from parsed answers, and consecutive `"tool"` messages are grouped into one `"user"` turn.

### ADR 4: How Each Offline Training Optimization Helped (`10.0% → 38.0%`)
1. **Prompt & Stop-Token Alignment (`v1 → v2`):** Aligning inference stop tokens (`"\n"`, `"###"`) and `Standard` vs. `Legacy` prompts improved exact match from `10.0% → 16.0%` (single-shot) and **`22.0%`** (`--graph`).
2. **Response-Only Loss Masking (`-100` in `python/train.py`, `v2 → v3`):** Computing cross-entropy loss only on the `RA:` target tokens prevented schema memorization (naive full-sequence training regressed to `8.0%` at 1,000 steps), monotonically lowering validation loss (`0.2865 → 0.1002`) and jumping Exact Match from **`22.0% → 38.0%`**.
3. **Structured Decoding (`repetition_penalty=1.0` in `python/server.py`):** Removed penalties on repeating table/column identifiers across projections and join conditions, raising execution rate to **`86%–88%`** and schema conformance to **`84%–86%`**.
4. **LangGraph Repair Loop (`--graph`):** Improved strict RA parse rate (`84% → 98%` in `v2`, `92% → 94%` in `v3`) and execution rate (`52% → 66%` in `v2`, `86% → 88%` in `v3`) by catching AST and `EXPLAIN` errors before returning.
5. **Post-Deployment Alignment (`python/train_rl.py`):** Logs live UI/CLI ratings (`feedback_log.jsonl`) for single-stage ORPO alignment (`trl.ORPOTrainer`) with frozen lower transformer layers (`layers.0..11`).

### ADR 5: Inline Schema Passthrough for `--online` Multi-DB Evaluation (`server.go`, `agent.go`, `eval.py`)
* **Decision:** Added optional `schema` passthrough on `POST /api/query` (`QueryRequest.Schema`) backed by `parseSchemaPrompt()`, which isolates tool retrieval/inspection to the provided Spider schema and sets `activeStore = nil` so `validate_ra` does not run `EXPLAIN` against unrelated `forge.db` tables.
* **Observed Impact & Remaining Gaps (`--delay 1.5` vs `--delay 5.0`):**
  * Slowing request pacing from `1.5s` to `5.0s` avoided most Gemini free-tier `429` burst retries (`~1050ms` `502`s in `doJSONPostWithRetry`), raising Exact Match from **`40.0%` (`8/20`) → `55.0%` (`11/20`)** and RA generation from **`40.0%` → `65.0%`**.
  * **Remaining `9` misses on `--delay 5.0`:** `7` `?` failures (residual `429` bursts at Q18–Q19 plus unsupported nested SQL like `NOT IN` / `INTERSECT` / `COUNT(DISTINCT)`) and `2` `!` SQLite execution errors (Q8 `ORDER BY count(*) DESC LIMIT 1` and Q14 `GROUP BY T1.department_id HAVING count(*) > 1`), where skipping per-DB `EXPLAIN` in inline-schema mode prevented `validate_ra` from catching SQLite column-scope issues mid-loop.
