"""
eval.py — Model Evaluation & Comparison
----------------------------------------
Evaluates your trained model against Spider dev questions and compares
it against a baseline. Run after training is complete.

Usage:
    python python/eval.py                          # eval your model
    python python/eval.py --compare sqlcoder       # compare vs sqlcoder baseline
    python python/eval.py --n 100                  # eval on first 100 questions
"""

import sys
import os
import re
import json
import math
import time
import sqlite3
import requests
import argparse
from collections import Counter
from datetime import datetime

PYTHON_DIR = os.path.dirname(os.path.abspath(__file__))
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

from graph_pipeline import (
    compile_ra_to_sql,
    parse_schema_catalog,
    validate_sql_schema_conformance,
    RAParseError,
)

# ─── Config ──────────────────────────────────────────────────────────────────
SERVER_URL     = "http://localhost:8000/v1/completions"
AGENT_URL      = "http://localhost:8000/v1/agent/query"
ONLINE_URL     = os.environ.get("ONLINE_AGENT_URL", "http://localhost:8080/api/query")
DEV_DATA_PATH  = "data/dev.json" if os.path.exists("data/dev.json") else "data/train_spider.json"
TABLES_PATH    = "data/tables.json"
DB_BASE_PATH   = "data/database"

PROMPT_TEMPLATE = """### Instruction:
Convert the SQL query to Relational Algebra.

### Input:
Question: {question}
Database: {db_id}
Schema: {schema}

### Response:
RA: """

# ─── Schema loader ───────────────────────────────────────────────────────────
def load_db_metadata(tables_path):
    """Load table columns and foreign-key adjacency per db_id from Spider tables.json."""
    with open(tables_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    meta = {}
    for db in data:
        db_id = db["db_id"]
        tables = db.get("table_names_original", [])
        columns = db.get("column_names_original", [])
        table_cols = {}
        for i, table in enumerate(tables):
            table_cols[table] = [c[1] for c in columns if c[0] == i]
        fk_adj = {t: set() for t in tables}
        for fk in db.get("foreign_keys", []):
            if len(fk) != 2:
                continue
            c1, c2 = fk
            if 0 <= c1 < len(columns) and 0 <= c2 < len(columns):
                t1_idx, t2_idx = columns[c1][0], columns[c2][0]
                if 0 <= t1_idx < len(tables) and 0 <= t2_idx < len(tables):
                    t1, t2 = tables[t1_idx], tables[t2_idx]
                    if t1 != t2:
                        fk_adj[t1].add(t2)
                        fk_adj[t2].add(t1)
        meta[db_id] = {"tables": tables, "table_cols": table_cols, "fk_adj": fk_adj}
    return meta


def _tokenize_ident(text):
    """Split camelCase and snake_case identifiers into lowercase search tokens."""
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    return [t for t in re.split(r"[^a-zA-Z0-9]+", expanded.lower()) if t]


def format_schema_tables(tables, table_cols, format_style="legacy"):
    parts = []
    for table in tables:
        cols = table_cols.get(table, [])
        if format_style == "legacy":
            parts.append(f"{table} {{ {', '.join(cols)} }}")
        else:
            parts.append(f"Table {table}: ({', '.join(cols)})")
    sep = " | " if format_style == "legacy" else "\n"
    return sep.join(parts)


def prune_schema_for_question(question, db_info, top_k=4, format_style="legacy"):
    """Select top-K tables via BM25 and expand 1-hop foreign-key neighbors."""
    tables = db_info["tables"]
    table_cols = db_info["table_cols"]
    if len(tables) <= top_k:
        return format_schema_tables(tables, table_cols, format_style=format_style)

    q_tokens = _tokenize_ident(question)
    docs = {
        t: _tokenize_ident(t) + [tok for col in table_cols[t] for tok in _tokenize_ident(col)]
        for t in tables
    }
    n_docs = len(tables)
    avgdl = sum(len(d) for d in docs.values()) / max(1, n_docs)
    df = Counter()
    for d in docs.values():
        for tok in set(d):
            df[tok] += 1

    k1, b = 1.5, 0.75
    scores = []
    for idx, t in enumerate(tables):
        tf = Counter(docs[t])
        dl = len(docs[t]) or 1
        score = 0.0
        for qt in q_tokens:
            if tf[qt] == 0:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            score += idf * (tf[qt] * (k1 + 1.0)) / (tf[qt] + k1 * (1.0 - b + b * dl / avgdl))
        scores.append((score, -idx, t))

    scores.sort(reverse=True)
    selected = {t for _, _, t in scores[:top_k]}
    fk_adj = db_info.get("fk_adj", {})
    for t in list(selected):
        selected.update(fk_adj.get(t, ()))
    ordered = [t for t in tables if t in selected]
    return format_schema_tables(ordered, table_cols, format_style=format_style)


def load_schemas(tables_path, format_style="legacy"):
    meta = load_db_metadata(tables_path)
    return {
        db_id: format_schema_tables(info["tables"], info["table_cols"], format_style=format_style)
        for db_id, info in meta.items()
    }

# ─── RA → SQL (Python port, same as train_rl.py) ─────────────────────────────
def strip_aliases(s):
    return re.sub(r'(?i)\bT\d+\.', '', s)

def _matching_paren(s, open_idx):
    depth = 0
    for i, c in enumerate(s[open_idx:]):
        if c == '(':   depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0: return open_idx + i
    return -1

def _find_structural_paren(s, from_idx):
    last_close = s.rfind(')')
    if last_close == -1: return -1
    for i in range(from_idx, len(s)):
        if s[i] == '(' and _matching_paren(s, i) == last_close:
            return i
    return -1

def _split_cols(s):
    s = s.strip()
    if not s or s == '*': return ['*']
    parts, depth, start = [], 0, 0
    for i, c in enumerate(s):
        if c == '(':   depth += 1
        elif c == ')': depth -= 1
        elif c == ',' and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    parts.append(s[start:].strip())
    return parts

def _parse(ra):
    ra = ra.strip()
    op_idx, op_char = -1, None
    for i, c in enumerate(ra):
        if c in ('γ','σ','π'):
            op_idx, op_char = i, c
            break
    if op_idx == -1:
        ra = ra.strip('() ')
        if '⨝' in ra:
            ji = ra.index('⨝')
            left = ra[:ji].strip()
            rest = ra[ji+len('⨝'):].strip()
            cond, right = '', rest
            if rest.startswith('_') or rest.startswith('{'):
                cs, ce = rest.find('{'), rest.find('}')
                if cs != -1 and ce != -1:
                    cond  = rest[cs+1:ce].strip()
                    right = rest[ce+1:].strip()
            return ('join', left, right, cond)
        return ('table', ra.strip())
    sp = _find_structural_paren(ra, op_idx)
    if sp == -1: return ('table', ra.strip())
    lp = _matching_paren(ra, sp)
    if lp == -1: return ('table', ra.strip())
    header = re.sub(r'[^a-zA-Z0-9\s><=!*._(),⨝]', '', ra[op_idx+1:sp]).strip()
    body   = ra[sp+1:lp].strip()
    if op_char == 'γ': return ('agg',  _split_cols(header), _parse(body))
    if op_char == 'σ':
        cond = header if header and header != '*' else '1=1'
        return ('sel', strip_aliases(cond), _parse(body))
    if op_char == 'π': return ('proj', _split_cols(header), _parse(body))
    return ('table', ra.strip())

def _to_source(node):
    if node[0] == 'table': return node[1].replace('⨝', ' NATURAL JOIN ')
    if node[0] == 'join':
        l = node[1].replace('⨝', ' NATURAL JOIN ')
        r = node[2].replace('⨝', ' NATURAL JOIN ')
        return f"{l} JOIN {r} ON {strip_aliases(node[3])}" if node[3] else f"{l} NATURAL JOIN {r}"
    return f"({_to_sql(node)}) AS sub"

def _to_sql(node):
    if node[0] == 'table': return "SELECT * FROM " + node[1].replace('⨝', ' NATURAL JOIN ')
    if node[0] == 'join':  return "SELECT * FROM " + _to_source(node)
    if node[0] == 'sel':   return f"SELECT * FROM {_to_source(node[2])} WHERE {node[1]}"
    if node[0] == 'proj':  return f"SELECT {', '.join(node[1])} FROM {_to_source(node[2])}"
    if node[0] == 'agg':
        fns = ('count','sum','avg','max','min')
        agg   = [c for c in node[1] if any(f in c.lower() for f in fns)]
        group = [strip_aliases(c) for c in node[1] if not any(f in c.lower() for f in fns)]
        sel   = group + agg
        q = f"SELECT {', '.join(sel) or 'COUNT(*)'} FROM {_to_source(node[2])}"
        if group: q += f" GROUP BY {', '.join(group)}"
        return q
    return ""

def ra_to_sql(ra_string):
    ra_string = re.sub(r'^RA:\s*', '', (ra_string or '').strip()).strip()
    if not ra_string:
        return None
    try:
        return compile_ra_to_sql(ra_string)
    except RAParseError:
        return None

# ─── Execution ────────────────────────────────────────────────────────────────
def execute_sql(db_id, sql):
    if not sql: return None
    db_path = os.path.join(DB_BASE_PATH, db_id, f"{db_id}.sqlite")
    if not os.path.exists(db_path): return None
    try:
        conn = sqlite3.connect(db_path)
        rows = conn.cursor().execute(sql).fetchall()
        conn.close()
        return sorted([str(r) for r in rows])
    except Exception:
        return None

# ─── LLM call ────────────────────────────────────────────────────────────────
def call_model(question, db_id, schema):
    prompt = PROMPT_TEMPLATE.format(question=question, db_id=db_id, schema=schema)
    try:
        resp = requests.post(SERVER_URL, json={
            "model": "local",
            "prompt": prompt,
            "max_tokens": 128,
            "temperature": 0.0,
            "stop": "\n"
        }, timeout=30)
        data = resp.json()
        return data["choices"][0]["text"].strip()
    except Exception as e:
        return f"ERROR: {e}"

def call_langgraph_agent(question, db_id, schema):
    db_path = os.path.join(DB_BASE_PATH, db_id, f"{db_id}.sqlite")
    try:
        resp = requests.post(AGENT_URL, json={
            "question": question,
            "db_id": db_id,
            "schema": schema,
            "db_path": db_path if os.path.exists(db_path) else "",
        }, timeout=45)
        data = resp.json()
        return data.get("ra", ""), data.get("sql")
    except Exception:
        return call_model(question, db_id, schema), None

def call_online_agent(question, db_id, schema, url=ONLINE_URL, auth_token=None):
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    try:
        resp = requests.post(url, json={
            "question": question,
            "db_id": db_id,
            "schema": schema,
        }, headers=headers, timeout=60)
        data = resp.json()
        if resp.status_code >= 400:
            return f"ERROR: {data.get('error', resp.status_code)}", None
        return data.get("ra", ""), data.get("sql")
    except Exception as e:
        return f"ERROR: {e}", None

# ─── Metrics ─────────────────────────────────────────────────────────────────
class Metrics:
    def __init__(self, name):
        self.name               = name
        self.total              = 0
        self.exact_match        = 0   # SQL result matches gold exactly
        self.exec_ok            = 0   # SQL executed without error
        self.parse_ok           = 0   # RA parsed to valid SQL
        self.ra_valid           = 0   # output contains RA operators
        self.schema_conformance = 0   # SQL tables & columns conform to schema
        self.errors             = []

    def record(self, ra, sql, result, gold_result, schema_ok=False, error=None):
        self.total += 1
        if any(op in (ra or '') for op in ('γ','σ','π','⨝','δ','τ','λ','ρ','∪','∩','−')):
            self.ra_valid += 1
        if sql:
            self.parse_ok += 1
        if schema_ok:
            self.schema_conformance += 1
        if result is not None:
            self.exec_ok += 1
        if result is not None and gold_result is not None and result == gold_result:
            self.exact_match += 1
        if error:
            self.errors.append(error)

    def summary(self):
        t = self.total or 1
        return {
            "model":              self.name,
            "total":              self.total,
            "exact_match":        self.exact_match,
            "exact_match_pct":    round(100 * self.exact_match / t, 1),
            "exec_accuracy":      round(100 * self.exec_ok / t, 1),
            "parse_rate":         round(100 * self.parse_ok / t, 1),
            "ra_valid_rate":      round(100 * self.ra_valid / t, 1),
            "schema_conformance": round(100 * self.schema_conformance / t, 1),
        }

def print_metrics(m):
    s = m.summary()
    print(f"\n{'-'*50}")
    print(f"  Model             : {s['model']}")
    print(f"  Questions         : {s['total']}")
    print(f"  Exact match       : {s['exact_match']} / {s['total']}  ({s['exact_match_pct']}%)")
    print(f"  SQL executed      : {s['exec_accuracy']}%  (ran without error)")
    print(f"  Schema conformance: {s['schema_conformance']}%  (valid tables/columns)")
    print(f"  SQL generated     : {s['parse_rate']}%  (RA parsed to valid SQL)")
    print(f"  RA valid          : {s['ra_valid_rate']}%  (output had RA operators)")
    print(f"{'-'*50}")

# ─── Main evaluation loop ─────────────────────────────────────────────────────
def evaluate(
    model_name,
    questions,
    schemas,
    n,
    use_graph=False,
    use_online=False,
    online_url=ONLINE_URL,
    auth_token=None,
    delay=0.0,
    db_meta=None,
    prune_schema=False,
    top_k=4,
    schema_style="legacy",
):
    metrics = Metrics(model_name)
    has_dbs = os.path.isdir(DB_BASE_PATH)
    print(f"\nEvaluating {model_name} on {n} questions...")
    if not has_dbs:
        print(f"  [Note] '{DB_BASE_PATH}' not found — reporting Schema Conformance, Parse %, and RA Valid % (run python/download_db.py for SQLite Exact Match).")
    print("  [Progress: . = correct  x = wrong  ! = SQL error  ? = parse fail]\n  ", end="", flush=True)

    for i, entry in enumerate(questions[:n]):
        question = entry["question"]
        db_id    = entry["db_id"]
        gold_sql = entry["query"]
        full_schema = schemas.get(db_id, "")
        schema = (
            prune_schema_for_question(question, db_meta[db_id], top_k=top_k, format_style=schema_style)
            if (prune_schema and db_meta and db_id in db_meta)
            else full_schema
        )
        catalog = parse_schema_catalog(full_schema)

        # Get model output
        if use_online:
            ra_output, generated_sql = call_online_agent(
                question, db_id, schema, url=online_url, auth_token=auth_token
            )
            if not generated_sql and ra_output and not str(ra_output).startswith("ERROR:"):
                generated_sql = ra_to_sql(ra_output)
        elif use_graph:
            ra_output, generated_sql = call_langgraph_agent(question, db_id, schema)
            if not generated_sql:
                generated_sql = ra_to_sql(ra_output)
        else:
            ra_output = call_model(question, db_id, schema)
            generated_sql = ra_to_sql(ra_output)

        schema_ok = bool(generated_sql) and len(validate_sql_schema_conformance(generated_sql, catalog)) == 0
        result        = execute_sql(db_id, generated_sql)
        gold_result   = execute_sql(db_id, gold_sql)

        # Progress indicator
        if result is not None and gold_result is not None and result == gold_result:
            print(".", end="", flush=True)
        elif generated_sql is None:
            print("?", end="", flush=True)
        elif result is None:
            print("!", end="", flush=True)
        else:
            print("x", end="", flush=True)

        if (i + 1) % 50 == 0:
            print(f"\n  [{i+1}/{n}]", end="", flush=True)
            print("\n  ", end="", flush=True)

        metrics.record(ra_output, generated_sql, result, gold_result, schema_ok=schema_ok)
        if delay > 0 and i + 1 < n:
            time.sleep(delay)

    print()
    return metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",       type=int, default=200,   help="Number of questions to evaluate")
    parser.add_argument("--data",    type=str, default=DEV_DATA_PATH, help="Path to Spider JSON dataset")
    parser.add_argument("--schema-style", choices=["legacy", "standard"], default=None, help="Schema formatting style (default: standard for --online, legacy otherwise)")
    parser.add_argument("--prune-schema", action="store_true", help="Prune tables per question via BM25 + 1-hop FK (mirrors Go retriever)")
    parser.add_argument("--top-k",   type=int, default=4,     help="Top-K BM25 tables before 1-hop FK expansion when --prune-schema is set")
    parser.add_argument("--graph",   action="store_true",     help="Evaluate via LangGraph /v1/agent/query endpoint")
    parser.add_argument("--online",  action="store_true",     help="Evaluate via Go online server (/api/query, e.g. Gemini/OpenAI/Anthropic)")
    parser.add_argument("--online-url", type=str, default=ONLINE_URL, help="Go online /api/query endpoint URL")
    parser.add_argument("--delay",   type=float, default=0.0, help="Optional delay in seconds between queries (rate-limit pacing)")
    parser.add_argument("--compare", type=str, default=None,  help="Compare against: sqlcoder JSON results file, or use baseline")
    parser.add_argument("--out",     type=str, default=None,  help="Save results to JSON file")
    args = parser.parse_args()

    schema_style = args.schema_style or ("standard" if args.online else "legacy")

    print("Loading data...")
    with open(args.data, "r", encoding="utf-8") as f:
        questions = json.load(f)
    db_meta = load_db_metadata(TABLES_PATH)
    schemas = load_schemas(TABLES_PATH, format_style=schema_style)

    n = min(args.n, len(questions))

    model_label = (
        "Your model (Online Go Agent)" if args.online
        else ("Your model (Llama-3.2-1B + LangGraph RA-SQL)" if args.graph else "Your model (RA-SQL)")
    )

    # Evaluate your model
    your_metrics = evaluate(
        model_label,
        questions,
        schemas,
        n,
        use_graph=args.graph,
        use_online=args.online,
        online_url=args.online_url,
        auth_token=os.environ.get("API_AUTH_TOKEN") or None,
        delay=args.delay,
        db_meta=db_meta,
        prune_schema=args.prune_schema,
        top_k=args.top_k,
        schema_style=schema_style,
    )
    print_metrics(your_metrics)

    # Compare against a baseline if requested
    bs = None
    if args.compare:
        print(f"\nComparison mode against: '{args.compare}'")
        
        if os.path.exists(args.compare):
            print(f"Loading previous results from {args.compare}...")
            try:
                with open(args.compare, "r", encoding="utf-8") as f:
                    prev_results = json.load(f)
                if "your_model" in prev_results:
                    bs = prev_results["your_model"]
                    print(f"Loaded metrics for model: {bs.get('model', 'Unknown')}")
            except Exception as e:
                print(f"Failed to load baseline JSON: {e}")

        if not bs:
            print("   This calls the same server — swap the model in server.py to compare.")
            print("   Start server.py with a different model, then re-run with --compare.")
            print("   Example baseline: a model that just returns 'SELECT * FROM <table>'")

            # Simple heuristic baseline for comparison: always select * from first table
            baseline = Metrics("Baseline (SELECT * heuristic)")
            for entry in questions[:n]:
                db_id    = entry["db_id"]
                gold_sql = entry["query"]
                # Naive: guess SELECT * from first table in gold SQL
                tables = re.findall(r'\bFROM\s+(\w+)', gold_sql, re.IGNORECASE)
                naive_sql = f"SELECT * FROM {tables[0]}" if tables else None
                result     = execute_sql(db_id, naive_sql)
                gold_result = execute_sql(db_id, gold_sql)
                baseline.record("", naive_sql, result, gold_result)

            print_metrics(baseline)
            bs = baseline.summary()

        # Side-by-side comparison
        ys = your_metrics.summary()
        baseline_name = bs.get('model', 'Baseline')[:12]
        print(f"\n{'-'*50}")
        print(f"  {'Metric':<25} {'Your Model':>12} {baseline_name:>12}")
        print(f"  {'-'*49}")
        for key, label in [
            ("exact_match_pct", "Exact match %"),
            ("exec_accuracy",   "SQL execution %"),
            ("parse_rate",      "SQL parse rate %"),
            ("ra_valid_rate",   "RA valid rate %"),
        ]:
            y = ys.get(key, 0)
            b = bs.get(key, 0)
            diff = y - b
            arrow = "+" if diff > 0 else ("-" if diff < 0 else "=")
            print(f"  {label:<25} {y:>11}%  {b:>11}%  {arrow} {abs(diff):.1f}%")
        print(f"{'-'*50}")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.out or f"eval_results_{timestamp}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        results = {"your_model": your_metrics.summary()}
        if bs:
            results["baseline"] = bs
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")
    print(f"\nSummary: {your_metrics.exact_match}/{n} exact matches "
          f"({your_metrics.summary()['exact_match_pct']}% accuracy)")

if __name__ == "__main__":
    main()