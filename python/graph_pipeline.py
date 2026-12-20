"""
graph_pipeline.py — LangGraph + LangChain Agentic Text-to-RA-to-SQL Pipeline
-----------------------------------------------------------------------------
Implements a multi-step LangGraph StateGraph using LangChain prompts and
runnables to translate natural-language questions into formal Relational Algebra
(π, σ, γ, ⨝, δ, τ, λ, ρ, ∪, ∩, −), validate syntax & schema conformance, and
optionally verify SQLite query plans prior to final SQL execution.
"""

from __future__ import annotations

import os
import re
import sqlite3
from typing import Any, Callable, Literal, Optional, TypedDict

import sqlglot
from sqlglot import exp
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.graph import END, START, StateGraph


# ─── LangChain Prompt Templates (aligned with SFT training template) ──────────

SIMPLE_RA_PROMPT = PromptTemplate.from_template(
    """### Instruction:
Convert the SQL query to Relational Algebra.

### Input:
Question: {question}
Database: {db_id}
Schema: {schema}

### Response:
RA: """
)

COMPLEX_RA_PROMPT = PromptTemplate.from_template(
    """### Instruction:
Convert the SQL query to Relational Algebra.

### Input:
Question: {question}
Database: {db_id}
Relevant Tables: {relevant_tables}
Schema: {schema}

### Response:
RA: """
)

REPAIR_RA_PROMPT = PromptTemplate.from_template(
    """### Instruction:
Convert the SQL query to Relational Algebra.

### Input:
Question: {question}
Database: {db_id}
Schema: {schema}
Previous RA: {previous_ra}
Validation Errors: {validation_errors}

### Response:
RA: """
)


# ─── Extended RA Strict Parser & SQL Compiler ────────────────────────────────

UNARY_OPS = ("γ", "σ", "π", "δ", "τ", "λ", "ρ")
SET_OPS = ("∪", "∩", "−")
ALL_RA_OPS = UNARY_OPS + ("⨝",) + SET_OPS


class RAParseError(ValueError):
    """Raised when a Relational Algebra expression has invalid syntax."""


def strip_aliases(text: str) -> str:
    """Remove Spider-style T1./T2. aliases outside single-quoted literals."""
    parts = re.split(r"('(?:[^']|'')*')", text)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?i)\bT\d+\.", "", parts[i])
    return "".join(parts)


def _matching_paren(s: str, open_idx: int) -> int:
    depth = 0
    in_single = False
    in_double = False
    for i in range(open_idx, len(s)):
        ch = s[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i
    return -1


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        if _matching_paren(s, 0) == len(s) - 1:
            s = s[1:-1].strip()
        else:
            break
    return s


def _validate_balanced_parens(s: str) -> None:
    depth = 0
    in_single = False
    in_double = False
    for ch in s:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    raise RAParseError("Unexpected closing parenthesis ')'")
    if in_single or in_double:
        raise RAParseError("Unterminated string literal")
    if depth != 0:
        raise RAParseError("Unclosed parenthesis '(' in expression")


def _find_structural_paren(s: str, from_idx: int) -> int:
    last_close = s.rfind(")")
    if last_close == -1:
        return -1
    in_single = False
    in_double = False
    for i in range(from_idx, len(s)):
        ch = s[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double and ch == "(":
            if _matching_paren(s, i) == last_close:
                return i
    return -1


def _split_cols(s: str) -> list[str]:
    s = s.strip()
    if not s or s == "*":
        return ["*"]
    parts: list[str] = []
    depth = 0
    start = 0
    in_single = False
    in_double = False
    for i, c in enumerate(s):
        if c == "'" and not in_double:
            in_single = not in_single
        elif c == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == "," and depth == 0:
                part = s[start:i].strip()
                if part:
                    parts.append(part)
                start = i + 1
    tail = s[start:].strip()
    if tail:
        parts.append(tail)
    return parts or ["*"]


def _split_top_level_set_op(s: str) -> Optional[tuple[str, str, str]]:
    depth = 0
    in_single = False
    in_double = False
    for i, c in enumerate(s):
        if c == "'" and not in_double:
            in_single = not in_single
        elif c == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif depth == 0 and c in SET_OPS:
                return s[:i].strip(), c, s[i + 1:].strip()
    return None


def _split_top_level_join(s: str) -> Optional[tuple[str, str, str]]:
    depth = 0
    brace_depth = 0
    in_single = False
    in_double = False
    for i, c in enumerate(s):
        if c == "'" and not in_double:
            in_single = not in_single
        elif c == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == "{":
                brace_depth += 1
            elif c == "}":
                brace_depth -= 1
            elif depth == 0 and brace_depth == 0 and c == "⨝":
                left = s[:i].strip()
                rest = s[i + 1:].strip()
                cond = ""
                right = rest
                if rest.startswith("_") or rest.startswith("{"):
                    cs = rest.find("{")
                    if cs == -1:
                        raise RAParseError("Malformed join predicate: missing '{'")
                    ce = rest.find("}", cs + 1)
                    if ce == -1:
                        raise RAParseError("Malformed join predicate: missing '}'")
                    cond = rest[cs + 1:ce].strip()
                    right = rest[ce + 1:].strip()
                if not left or not right:
                    raise RAParseError("Join operator ⨝ requires both left and right relations")
                return left, cond, right
    return None


def _clean_header(s: str) -> str:
    s = s.strip()
    out: list[str] = []
    in_single = False
    in_double = False
    for ch in s:
        if ch == "'" and not in_double:
            in_single = not in_single
            out.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            out.append(ch)
        elif in_single or in_double or ch.isalnum() or ch in " ><=!*._(),+-/%:":
            out.append(ch)
    return "".join(out).strip()


def _split_having(header: str) -> tuple[str, str]:
    m = re.search(r"(?i)\bHAVING\b", header)
    if not m:
        return header.strip(), ""
    return header[:m.start()].strip(), header[m.end():].strip()


def extract_ra_line(raw: str) -> str:
    """Extract the most likely Relational Algebra line from raw LLM output."""
    cleaned = raw.replace("\r\n", "\n").strip()
    cleaned = re.sub(r"(?i)^RA:\s*", "", cleaned).strip()
    for line in cleaned.splitlines():
        candidate = re.sub(r"(?i)^RA:\s*", "", line.strip()).strip()
        if any(op in candidate for op in ALL_RA_OPS):
            return candidate
    return cleaned.splitlines()[0].strip() if cleaned else ""


def parse_ra_strict(ra_expr: str) -> tuple:
    """Strictly parse an extended Relational Algebra string into an AST tuple."""
    ra_expr = re.sub(r"(?i)^RA:\s*", "", ra_expr.strip()).strip()
    if not ra_expr:
        raise RAParseError("Empty Relational Algebra expression")
    _validate_balanced_parens(ra_expr)
    return _parse_expr(ra_expr)


def _parse_expr(expr: str) -> tuple:
    expr = _strip_outer_parens(expr)
    if not expr:
        raise RAParseError("Empty sub-expression")

    set_split = _split_top_level_set_op(expr)
    if set_split:
        left, op, right = set_split
        return ("setop", op, _parse_expr(left), _parse_expr(right))

    join_split = _split_top_level_join(expr)
    if join_split:
        left, cond, right = join_split
        return ("join", _parse_expr(left), _parse_expr(right), strip_aliases(cond))

    lead = expr[0]
    if lead in UNARY_OPS:
        sp = _find_structural_paren(expr, 1)
        if sp == -1:
            raise RAParseError(f"Missing body parentheses for operator '{lead}'")
        lp = _matching_paren(expr, sp)
        if lp == -1:
            raise RAParseError(f"Unclosed parenthesis for operator '{lead}'")
        trailing = expr[lp + 1:].strip()
        if trailing:
            raise RAParseError(f"Unexpected trailing tokens '{trailing}' after '{lead}(...)'")

        header = _clean_header(expr[1:sp])
        body = expr[sp + 1:lp].strip()
        if not body:
            raise RAParseError(f"Empty body for operator '{lead}'")
        child = _parse_expr(body)

        if lead == "γ":
            cols_part, having_part = _split_having(header)
            return ("agg", _split_cols(cols_part), child, strip_aliases(having_part))
        if lead == "σ":
            cond = header if header and header != "*" else "1=1"
            return ("sel", strip_aliases(cond), child)
        if lead == "π":
            return ("proj", _split_cols(header), child)
        if lead == "δ":
            return ("distinct", child)
        if lead == "τ":
            if not header:
                raise RAParseError("Sort operator 'τ' requires at least one column")
            return ("sort", [strip_aliases(c) for c in _split_cols(header)], child)
        if lead == "λ":
            if not header.isdigit() or int(header) <= 0:
                raise RAParseError(f"Limit operator 'λ' requires a positive integer, got '{header}'")
            return ("limit", int(header), child)
        if lead == "ρ":
            if not header:
                raise RAParseError("Rename operator 'ρ' requires an alias")
            return ("rename", header, child)

    if any(op in expr for op in UNARY_OPS + SET_OPS):
        raise RAParseError(f"Malformed RA expression near '{expr}'")

    candidate = expr.strip()
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", candidate):
        raise RAParseError(f"Invalid relation name '{expr}'")
    return ("table", candidate)


def _to_source(node: tuple, alias_counter: list[int]) -> str:
    kind = node[0]
    if kind == "table":
        return node[1]
    if kind == "join":
        left = _to_source(node[1], alias_counter)
        right = _to_source(node[2], alias_counter)
        cond = node[3]
        return f"{left} JOIN {right} ON {cond}" if cond else f"{left} NATURAL JOIN {right}"
    if kind == "rename":
        alias = re.sub(r"[^a-zA-Z0-9_]", "", node[1]) or "sub"
        if node[2][0] == "table":
            return f"{node[2][1]} AS {alias}"
        return f"({_to_sql(node[2], alias_counter)}) AS {alias}"

    alias_counter[0] += 1
    suffix = "" if alias_counter[0] == 1 else str(alias_counter[0])
    return f"({_to_sql(node, alias_counter)}) AS sub{suffix}"


def _to_sql(node: tuple, alias_counter: Optional[list[int]] = None) -> str:
    if alias_counter is None:
        alias_counter = [0]

    kind = node[0]
    if kind == "table":
        return f"SELECT * FROM {node[1]}"
    if kind == "join":
        return f"SELECT * FROM {_to_source(node, alias_counter)}"
    if kind == "sel":
        return f"SELECT * FROM {_to_source(node[2], alias_counter)} WHERE {node[1]}"
    if kind == "proj":
        cols = ", ".join(strip_aliases(c) for c in node[1])
        return f"SELECT {cols} FROM {_to_source(node[2], alias_counter)}"
    if kind == "agg":
        fns = ("count", "sum", "avg", "max", "min")
        agg = [strip_aliases(c) for c in node[1] if any(f in c.lower() for f in fns)]
        group = [strip_aliases(c) for c in node[1] if not any(f in c.lower() for f in fns)]
        sel = group + agg
        q = f"SELECT {', '.join(sel) or 'COUNT(*)'} FROM {_to_source(node[2], alias_counter)}"
        if group:
            q += f" GROUP BY {', '.join(group)}"
        if len(node) > 3 and node[3]:
            q += f" HAVING {node[3]}"
        return q
    if kind == "distinct":
        inner = _to_sql(node[1], alias_counter)
        if inner.upper().startswith("SELECT DISTINCT "):
            return inner
        if inner.upper().startswith("SELECT "):
            return "SELECT DISTINCT " + inner[7:]
        return f"SELECT DISTINCT * FROM {_to_source(node[1], alias_counter)}"
    if kind == "sort":
        cols = ", ".join(node[1])
        return f"SELECT * FROM {_to_source(node[2], alias_counter)} ORDER BY {cols}"
    if kind == "limit":
        return f"SELECT * FROM {_to_source(node[2], alias_counter)} LIMIT {node[1]}"
    if kind == "rename":
        return f"SELECT * FROM {_to_source(node, alias_counter)}"
    if kind == "setop":
        op_map = {"∪": "UNION", "∩": "INTERSECT", "−": "EXCEPT"}
        sql_op = op_map.get(node[1], "UNION")
        return f"{_to_sql(node[2], alias_counter)} {sql_op} {_to_sql(node[3], alias_counter)}"
    return ""


def compile_ra_to_sql(ra_expr: str) -> str:
    """Parse an RA expression strictly and compile it into SQL."""
    ast = parse_ra_strict(ra_expr)
    sql = _to_sql(ast)
    if not sql.strip().upper().startswith("SELECT"):
        raise RAParseError("Compiled SQL did not produce a valid SELECT statement")
    return sql


# ─── Schema Catalog & Validation Helpers ─────────────────────────────────────

def parse_schema_catalog(schema_text: str) -> dict[str, set[str]]:
    """Parse 'Table <name>: (<col1>, <col2>)' or legacy 'name { col1, col2 }' schemas."""
    catalog: dict[str, set[str]] = {}
    if not schema_text:
        return catalog

    for line in schema_text.splitlines():
        line = line.strip()
        if not line:
            continue
        m_std = re.match(r"(?i)^Table\s+([a-zA-Z0-9_]+)\s*:\s*\(([^)]*)\)", line)
        if m_std:
            tbl = m_std.group(1).lower()
            cols = {c.strip().split()[0].lower() for c in m_std.group(2).split(",") if c.strip()}
            catalog[tbl] = cols
            continue

        for seg in line.split("|"):
            m_leg = re.match(r"^\s*([a-zA-Z0-9_]+)\s*\{\s*([^}]*)\s*\}", seg.strip())
            if m_leg:
                tbl = m_leg.group(1).lower()
                cols = {c.strip().lower() for c in m_leg.group(2).split(",") if c.strip()}
                catalog[tbl] = cols

    return catalog


def validate_sql_schema_conformance(sql_query: str, catalog: dict[str, set[str]]) -> list[str]:
    """Verify via sqlglot AST that referenced tables and columns exist in the schema catalog."""
    if not catalog:
        return []

    errors: list[str] = []
    try:
        parsed = sqlglot.parse_one(sql_query, read="sqlite")
    except Exception as exc:
        return [f"SQL parse error: {exc}"]

    # Ignore internal generated subquery aliases (e.g., sub, sub2) and CTEs.
    subquery_aliases = {
        alias.alias.lower()
        for alias in parsed.find_all(exp.TableAlias)
        if alias.alias
    }
    cte_names = {
        cte.alias_or_name.lower()
        for cte in parsed.find_all(exp.CTE)
        if cte.alias_or_name
    }

    referenced_tables: list[str] = []
    for tbl in parsed.find_all(exp.Table):
        name = (tbl.name or "").lower()
        if not name or name in cte_names:
            continue
        if name not in catalog:
            errors.append(f"Unknown table '{tbl.name}' (available: {', '.join(sorted(catalog))})")
        else:
            referenced_tables.append(name)

    if errors:
        return errors

    # Build active column pool from referenced tables + SELECT aliases.
    select_aliases = {
        a.alias.lower()
        for a in parsed.find_all(exp.Alias)
        if a.alias
    }
    active_cols: set[str] = set()
    for t in referenced_tables:
        active_cols.update(catalog.get(t, set()))

    for col in parsed.find_all(exp.Column):
        col_name = (col.name or "").lower()
        if not col_name or col_name == "*":
            continue
        tbl_qual = (col.table or "").lower()
        if tbl_qual:
            if tbl_qual in subquery_aliases:
                if active_cols and col_name not in active_cols and col_name not in select_aliases:
                    errors.append(f"Unknown column '{col.table}.{col.name}'")
            elif tbl_qual not in catalog:
                errors.append(f"Unknown table qualifier '{col.table}' on column '{col.name}'")
            elif col_name not in catalog[tbl_qual]:
                errors.append(
                    f"Unknown column '{col.name}' on table '{col.table}' "
                    f"(columns: {', '.join(sorted(catalog[tbl_qual]))})"
                )
        else:
            if active_cols and col_name not in active_cols and col_name not in select_aliases:
                errors.append(f"Unknown column '{col.name}' not found in tables {referenced_tables}")

    return errors


def validate_sqlite_explain(sql_query: str, db_path: str) -> list[str]:
    """Run read-only EXPLAIN QUERY PLAN against a local SQLite database file."""
    if not db_path or not os.path.exists(db_path):
        return []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            conn.execute(f"EXPLAIN QUERY PLAN {sql_query}")
        finally:
            conn.close()
        return []
    except Exception as exc:
        return [f"SQLite validation failed: {exc}"]


# ─── LangGraph State & Nodes ─────────────────────────────────────────────────

class RAGraphState(TypedDict, total=False):
    question: str
    db_id: str
    schema: str
    db_path: str
    mode: str
    complexity: str
    relevant_tables: list[str]
    schema_catalog: dict[str, list[str]]
    ra_expression: str
    sql_query: str
    best_ra_expression: str
    best_sql_query: str
    validation_errors: list[str]
    is_valid: bool
    attempt: int
    max_attempts: int
    trace: list[dict[str, Any]]


def _build_llm_chain(llm_runnable: Runnable, prompt: PromptTemplate) -> Runnable:
    return prompt | llm_runnable | StrOutputParser()


def _coerce_prompt_str(prompt_input: Any) -> str:
    return prompt_input.to_string() if hasattr(prompt_input, "to_string") else str(prompt_input)


def build_ra_graph(
    llm_fn: Callable[[str], str] | Runnable,
    max_simple_attempts: int = 2,
    max_complex_attempts: int = 3,
):
    """Build and compile the LangGraph StateGraph for multi-step RA-to-SQL translation."""
    llm_runnable: Runnable = (
        llm_fn
        if isinstance(llm_fn, Runnable)
        else RunnableLambda(lambda prompt_val: llm_fn(_coerce_prompt_str(prompt_val)))
    )
    simple_chain = _build_llm_chain(llm_runnable, SIMPLE_RA_PROMPT)
    complex_chain = _build_llm_chain(llm_runnable, COMPLEX_RA_PROMPT)
    repair_chain = _build_llm_chain(llm_runnable, REPAIR_RA_PROMPT)

    def analyze_schema_node(state: RAGraphState) -> RAGraphState:
        question = state.get("question", "")
        schema_text = state.get("schema", "")
        catalog_sets = parse_schema_catalog(schema_text)
        catalog = {k: sorted(v) for k, v in catalog_sets.items()}

        q_lower = question.lower()
        q_tokens = set(re.findall(r"[a-z0-9_]+", q_lower))
        relevant: list[str] = []
        for tbl, cols in catalog_sets.items():
            if tbl in q_lower or tbl.rstrip("s") in q_lower or (q_tokens & cols):
                relevant.append(tbl)
        if not relevant:
            relevant = sorted(catalog_sets.keys())

        complex_markers = (
            "join", "each", "per ", "average", "avg", "count", "sum",
            "most", "least", "highest", "lowest", "order", "top ",
            "at least", "more than", "greater than", "having", "both",
            "neither", "except", "not in",
        )
        is_complex = (
            len(relevant) > 1
            or len(catalog) > 2
            or any(m in q_lower for m in complex_markers)
        )
        complexity = "complex" if is_complex else "simple"
        max_attempts = state.get("max_attempts") or (
            max_complex_attempts if is_complex else max_simple_attempts
        )

        trace = list(state.get("trace") or [])
        trace.append({
            "step": "analyze_and_route",
            "complexity": complexity,
            "relevant_tables": relevant,
            "max_attempts": max_attempts,
        })
        return {
            "complexity": complexity,
            "relevant_tables": relevant,
            "schema_catalog": catalog,
            "attempt": 0,
            "max_attempts": max_attempts,
            "best_ra_expression": "",
            "best_sql_query": "",
            "validation_errors": [],
            "is_valid": False,
            "trace": trace,
        }

    def generate_ra_node(state: RAGraphState) -> RAGraphState:
        attempt = int(state.get("attempt", 0)) + 1
        errors = state.get("validation_errors") or []
        prev_ra = state.get("ra_expression", "")

        if attempt > 1 and errors:
            raw_output = repair_chain.invoke({
                "question": state.get("question", ""),
                "db_id": state.get("db_id", "sqlite"),
                "schema": state.get("schema", ""),
                "previous_ra": prev_ra,
                "validation_errors": "; ".join(errors),
            })
            route_used = "repair"
        elif state.get("complexity") == "complex":
            raw_output = complex_chain.invoke({
                "question": state.get("question", ""),
                "db_id": state.get("db_id", "sqlite"),
                "relevant_tables": ", ".join(state.get("relevant_tables") or []),
                "schema": state.get("schema", ""),
            })
            route_used = "complex"
        else:
            raw_output = simple_chain.invoke({
                "question": state.get("question", ""),
                "db_id": state.get("db_id", "sqlite"),
                "schema": state.get("schema", ""),
            })
            route_used = "simple"

        ra_expr = extract_ra_line(raw_output)
        trace = list(state.get("trace") or [])
        trace.append({
            "step": "generate_ra",
            "attempt": attempt,
            "route": route_used,
            "ra_expression": ra_expr,
        })
        return {
            "attempt": attempt,
            "ra_expression": ra_expr,
            "trace": trace,
        }

    def validate_ra_syntax_node(state: RAGraphState) -> RAGraphState:
        ra_expr = state.get("ra_expression", "")
        trace = list(state.get("trace") or [])
        try:
            sql = compile_ra_to_sql(ra_expr)
            trace.append({
                "step": "validate_ra_syntax",
                "ok": True,
                "sql_query": sql,
            })
            return {
                "sql_query": sql,
                "best_ra_expression": ra_expr,
                "best_sql_query": sql,
                "validation_errors": [],
                "is_valid": True,
                "trace": trace,
            }
        except RAParseError as exc:
            err = f"RA syntax error: {exc}"
            trace.append({
                "step": "validate_ra_syntax",
                "ok": False,
                "error": err,
            })
            # Preserve the last syntactically valid candidate if repair retries exhaust.
            out: RAGraphState = {
                "sql_query": "",
                "validation_errors": [err],
                "is_valid": False,
                "trace": trace,
            }
            exhausted = int(state.get("attempt", 0)) >= int(state.get("max_attempts", 2))
            if exhausted and state.get("best_ra_expression"):
                out["ra_expression"] = state["best_ra_expression"]
                out["sql_query"] = state.get("best_sql_query", "")
            return out

    def validate_schema_node(state: RAGraphState) -> RAGraphState:
        sql_query = state.get("sql_query", "")
        catalog_raw = state.get("schema_catalog") or {}
        catalog = {k: set(v) for k, v in catalog_raw.items()}
        errors = validate_sql_schema_conformance(sql_query, catalog)

        db_path = state.get("db_path", "")
        if not errors and db_path:
            errors.extend(validate_sqlite_explain(sql_query, db_path))

        ok = len(errors) == 0
        trace = list(state.get("trace") or [])
        trace.append({
            "step": "validate_schema_and_sqlite",
            "ok": ok,
            "errors": errors,
        })
        return {
            "validation_errors": errors,
            "is_valid": ok,
            "trace": trace,
        }

    def route_after_syntax(
        state: RAGraphState,
    ) -> Literal["validate_schema_and_sqlite", "generate_ra", "__end__"]:
        if state.get("is_valid"):
            return "validate_schema_and_sqlite"
        if int(state.get("attempt", 0)) < int(state.get("max_attempts", 2)):
            return "generate_ra"
        return END

    def route_after_schema(
        state: RAGraphState,
    ) -> Literal["generate_ra", "__end__"]:
        if state.get("is_valid"):
            return END
        if int(state.get("attempt", 0)) < int(state.get("max_attempts", 2)):
            return "generate_ra"
        return END

    graph = StateGraph(RAGraphState)
    graph.add_node("analyze_and_route", analyze_schema_node)
    graph.add_node("generate_ra", generate_ra_node)
    graph.add_node("validate_ra_syntax", validate_ra_syntax_node)
    graph.add_node("validate_schema_and_sqlite", validate_schema_node)

    graph.add_edge(START, "analyze_and_route")
    graph.add_edge("analyze_and_route", "generate_ra")
    graph.add_edge("generate_ra", "validate_ra_syntax")
    graph.add_conditional_edges("validate_ra_syntax", route_after_syntax)
    graph.add_conditional_edges("validate_schema_and_sqlite", route_after_schema)

    return graph.compile()


def run_ra_pipeline(
    question: str,
    schema: str,
    llm_fn: Callable[[str], str] | Runnable,
    db_id: str = "sqlite",
    db_path: str = "",
    mode: str = "standard",
    max_attempts: Optional[int] = None,
) -> RAGraphState:
    """Convenience helper to compile and invoke the LangGraph RA pipeline."""
    app = build_ra_graph(llm_fn)
    initial_state: RAGraphState = {
        "question": question,
        "db_id": db_id,
        "schema": schema,
        "db_path": db_path,
        "mode": mode,
    }
    if max_attempts is not None:
        initial_state["max_attempts"] = max_attempts
    return app.invoke(initial_state)
