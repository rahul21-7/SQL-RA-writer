import json
import os
import sqlite3
import sys

PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import eval as eval_mod
import graph_pipeline
import prepare_data


def test_translate_to_ra_preserves_clauses():
    sql = "SELECT DISTINCT name, age FROM head WHERE born_state = 'Alabama' ORDER BY age DESC LIMIT 5"
    ra = prepare_data.translate_to_ra(sql)
    assert "δ" in ra
    assert "τ" in ra
    assert "λ 5" in ra
    assert "σ" in ra
    assert "born_state = 'Alabama'" in ra


def test_translate_to_ra_preserves_join_on_and_having():
    sql = (
        "SELECT d.name, COUNT(*) FROM employees e "
        "JOIN departments d ON e.dept_id = d.id "
        "GROUP BY d.name HAVING COUNT(*) > 2"
    )
    ra = prepare_data.translate_to_ra(sql)
    assert "⨝_{" in ra
    assert "employees.dept_id = departments.id" in ra
    assert "HAVING" in ra
    assert "γ" in ra


def test_load_schemas_standard_and_legacy(tmp_path):
    tables_file = tmp_path / "tables.json"
    tables_file.write_text(
        json.dumps([
            {
                "db_id": "office",
                "table_names_original": ["departments", "employees"],
                "column_names_original": [[-1, "*"], [0, "id"], [0, "name"], [1, "id"], [1, "salary"]],
            }
        ]),
        encoding="utf-8",
    )

    std = prepare_data.load_schemas(str(tables_file), format_style="standard")
    assert "Table departments: (id, name)" in std["office"]
    assert "Table employees: (id, salary)" in std["office"]

    leg = prepare_data.load_schemas(str(tables_file), format_style="legacy")
    assert "departments { id, name } | employees { id, salary }" == leg["office"]


def test_eval_ra_to_sql_roundtrip():
    sql = eval_mod.ra_to_sql("π name, salary (σ salary > 70000 (employees))")
    assert sql == "SELECT name, salary FROM (SELECT * FROM employees WHERE salary > 70000) AS sub"

    agg_sql = eval_mod.ra_to_sql("γ dept_id, count(*) (employees)")
    assert agg_sql == "SELECT dept_id, count(*) FROM employees GROUP BY dept_id"


def test_langgraph_simple_pipeline_and_sqlite_explain(tmp_path):
    db_file = tmp_path / "office.sqlite"
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, salary INTEGER)")
    conn.execute("INSERT INTO employees VALUES (1, 'Alice', 90000)")
    conn.commit()
    conn.close()

    schema = "Table employees: (id, name, salary)"
    prompts_seen = []

    def mock_llm(prompt: str) -> str:
        prompts_seen.append(prompt)
        return "π name (employees)"

    res = graph_pipeline.run_ra_pipeline(
        question="Show employee names",
        schema=schema,
        llm_fn=mock_llm,
        db_id="office",
        db_path=str(db_file),
    )
    assert res["is_valid"] is True
    assert res["complexity"] == "simple"
    assert res["attempt"] == 1
    assert res["sql_query"] == "SELECT name FROM employees"
    assert len(prompts_seen) == 1


def test_langgraph_complex_repair_loop_catches_syntax_and_schema_hallucination(tmp_path):
    db_file = tmp_path / "company.sqlite"
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER, salary INTEGER)")
    conn.commit()
    conn.close()

    schema = (
        "Table departments: (id, name)\n"
        "Table employees: (id, name, dept_id, salary)"
    )
    responses = iter([
        "π employees.name (σ salary > 70000 (employees",  # attempt 1: unbalanced paren syntax error
        "π employees.ghost_col (employees ⨝_{employees.dept_id = departments.id} departments)",  # attempt 2: hallucinated column
        "π employees.name, departments.name (employees ⨝_{employees.dept_id = departments.id} departments)",  # attempt 3: valid
    ])
    prompts_seen = []

    def mock_llm(prompt: str) -> str:
        prompts_seen.append(prompt)
        return next(responses)

    res = graph_pipeline.run_ra_pipeline(
        question="List each employee name and their department name",
        schema=schema,
        llm_fn=mock_llm,
        db_id="company",
        db_path=str(db_file),
    )
    assert res["complexity"] == "complex"
    assert res["is_valid"] is True
    assert res["attempt"] == 3
    assert "ghost_col" in prompts_seen[2]
    assert "departments.name" in res["sql_query"]
    assert "JOIN departments ON employees.dept_id = departments.id" in res["sql_query"]


def test_server_agent_query_endpoint_with_langgraph(monkeypatch):
    from fastapi.testclient import TestClient
    import server as srv_mod

    monkeypatch.setattr(srv_mod, "generate_ra", lambda prompt, **kwargs: "π name (employees)")
    client = TestClient(srv_mod.app)

    resp = client.post("/v1/agent/query", json={
        "question": "List employee names",
        "db_id": "office",
        "schema": "Table employees: (id, name, salary)",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is True
    assert body["sql"] == "SELECT name FROM employees"
    assert body["attempts"] == 1
    assert any(step["step"] == "validate_schema_and_sqlite" for step in body["trace"])


def test_eval_strict_ra_to_sql_rejects_malformed_and_supports_legacy_schema(tmp_path):
    assert eval_mod.ra_to_sql("π name (employees") is None
    assert eval_mod.ra_to_sql("not a valid RA expression!") is None

    tables_file = tmp_path / "tables.json"
    tables_file.write_text(
        json.dumps([
            {
                "db_id": "office",
                "table_names_original": ["employees"],
                "column_names_original": [[-1, "*"], [0, "id"], [0, "name"]],
            }
        ]),
        encoding="utf-8",
    )
    leg = eval_mod.load_schemas(str(tables_file), format_style="legacy")
    assert leg["office"] == "employees { id, name }"
    std = eval_mod.load_schemas(str(tables_file), format_style="standard")
    assert std["office"] == "Table employees: (id, name)"


def test_langgraph_preserves_valid_syntax_fallback_and_sft_instruction():
    schema = "employees { id, name }"
    responses = iter([
        "π ghost_col (employees)",  # attempt 1: valid RA syntax, invalid column
        "π (broken syntax",         # attempt 2: broken syntax on final attempt
    ])
    prompts_seen = []

    def mock_llm(prompt: str) -> str:
        prompts_seen.append(prompt)
        return next(responses)

    res = graph_pipeline.run_ra_pipeline(
        question="Show employee names",
        schema=schema,
        llm_fn=mock_llm,
        db_id="office",
        max_attempts=2,
    )
    assert all("Convert the SQL query to Relational Algebra." in p for p in prompts_seen)
    assert res["is_valid"] is False
    assert res["ra_expression"] == "π ghost_col (employees)"
    assert res["sql_query"] == "SELECT ghost_col FROM employees"


def test_server_truncate_at_stop():
    import server as srv_mod

    raw = "\n  π name (employees)\n### Input:\nQuestion: extra"
    assert srv_mod._truncate_at_stop(raw, ["\n", "###"]) == "π name (employees)"


def test_eval_bm25_and_fk_schema_pruning(tmp_path):
    tables_file = tmp_path / "tables.json"
    tables_file.write_text(
        json.dumps([
            {
                "db_id": "corp",
                "table_names_original": ["employees", "departments", "projects", "logs"],
                "column_names_original": [
                    [-1, "*"],
                    [0, "id"], [0, "emp_name"], [0, "dept_id"],
                    [1, "id"], [1, "dept_name"],
                    [2, "id"], [2, "title"],
                    [3, "id"], [3, "event_msg"],
                ],
                "foreign_keys": [[3, 4]],  # employees.dept_id -> departments.id
            }
        ]),
        encoding="utf-8",
    )
    meta = eval_mod.load_db_metadata(str(tables_file))
    pruned = eval_mod.prune_schema_for_question(
        "List emp_name values", meta["corp"], top_k=1, format_style="legacy"
    )
    assert "employees {" in pruned
    assert "departments {" in pruned  # pulled via 1-hop FK from employees
    assert "logs {" not in pruned


def test_eval_online_agent_mode(monkeypatch, tmp_path):
    db_dir = tmp_path / "concert_singer"
    db_dir.mkdir(parents=True)
    db_file = db_dir / "concert_singer.sqlite"
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, concert_name TEXT)")
    conn.execute("INSERT INTO concert VALUES (1, 'Live Aid')")
    conn.commit()
    conn.close()

    monkeypatch.setattr(eval_mod, "DB_BASE_PATH", str(tmp_path))

    class FakeResp:
        status_code = 200

        def json(self):
            return {
                "ra": "π concert_name (concert)",
                "sql": "SELECT concert_name FROM concert",
            }

    seen = {}

    def fake_post(url, json=None, headers=None, timeout=60):
        seen["url"] = url
        seen["payload"] = json
        return FakeResp()

    monkeypatch.setattr(eval_mod.requests, "post", fake_post)

    questions = [
        {
            "question": "List all concert names",
            "db_id": "concert_singer",
            "query": "SELECT concert_name FROM concert",
        }
    ]
    schemas = {"concert_singer": "Table concert: (concert_id, concert_name)"}

    metrics = eval_mod.evaluate(
        "Online Test",
        questions,
        schemas,
        n=1,
        use_online=True,
        online_url="http://localhost:8080/api/query",
    )
    summary = metrics.summary()
    assert seen["url"] == "http://localhost:8080/api/query"
    assert seen["payload"]["schema"] == "Table concert: (concert_id, concert_name)"
    assert summary["exact_match_pct"] == 100.0
    assert summary["schema_conformance"] == 100.0
    assert summary["parse_rate"] == 100.0
    assert summary["ra_valid_rate"] == 100.0
