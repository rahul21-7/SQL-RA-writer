import json
import os
import sys

PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import eval as eval_mod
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
