import argparse
import json
import re
import sqlglot
from sqlglot import exp


def _resolve_aliases(text: str, alias_map: dict) -> str:
    if not alias_map or not text:
        return text
    # Replace alias.col outside single-quoted literals.
    parts = re.split(r"('(?:[^']|'')*')", text)
    for i in range(0, len(parts), 2):
        for alias, table in alias_map.items():
            parts[i] = re.sub(rf"\b{re.escape(alias)}\.", f"{table}.", parts[i])
    return "".join(parts)


def translate_to_ra(sql_query: str) -> str:
    """Convert a SQL query into extended Relational Algebra (π, σ, γ, ⨝, δ, τ, λ)."""
    try:
        node = sqlglot.parse_one(sql_query, read="sqlite")

        # Collect table aliases (e.g. "employees e" -> {"e": "employees"})
        alias_map = {}
        for tbl in node.find_all(exp.Table):
            if tbl.alias and tbl.name:
                alias_map[tbl.alias] = tbl.name

        # 1. TABLE SOURCE & EXPLICIT JOINS
        from_node = node.args.get("from_") or node.args.get("from")
        table_expr = from_node.this.name if (from_node and isinstance(from_node.this, exp.Table)) else None
        if not table_expr:
            tables = [t.name for t in node.find_all(exp.Table)]
            unique_tables = list(dict.fromkeys(tables))
            table_str = " ⨝ ".join(unique_tables) if unique_tables else "UNKNOWN_TABLE"
        else:
            table_str = table_expr
            for join_node in node.args.get("joins") or []:
                right_tbl = join_node.this.name if isinstance(join_node.this, exp.Table) else join_node.this.sql()
                on_expr = join_node.args.get("on")
                if on_expr:
                    on_sql = _resolve_aliases(on_expr.sql(), alias_map)
                    table_str = f"({table_str} ⨝_{{{on_sql}}} {right_tbl})"
                else:
                    table_str = f"({table_str} ⨝ {right_tbl})"

        # 2. SELECTION (σ)
        where_node = node.find(exp.Where)
        if where_node:
            where_sql = _resolve_aliases(where_node.this.sql(), alias_map)
            cur = f"σ {where_sql} ({table_str})"
        else:
            cur = table_str

        # 3. PROJECTION / AGGREGATE (π / γ)
        select_node = node if isinstance(node, exp.Select) else node.find(exp.Select)
        projections = []
        is_agg = False
        if select_node:
            for expr in select_node.expressions:
                proj_sql = _resolve_aliases(expr.sql(), alias_map).lower()
                projections.append(proj_sql)
                if any(fn in proj_sql for fn in ["count(", "sum(", "avg(", "max(", "min("]):
                    is_agg = True

        group_node = node.args.get("group")
        if group_node:
            is_agg = True

        having_node = node.args.get("having")
        proj_str = ", ".join(projections) if projections else "*"

        if is_agg:
            if having_node:
                having_sql = _resolve_aliases(having_node.this.sql(), alias_map)
                cur = f"γ {proj_str} HAVING {having_sql} ({cur})"
            else:
                cur = f"γ {proj_str} ({cur})"
        else:
            cur = f"π {proj_str} ({cur})"

        # 4. DISTINCT (δ)
        if select_node and select_node.args.get("distinct"):
            cur = f"δ ({cur})"

        # 5. ORDER BY (τ)
        order_node = node.args.get("order")
        if order_node:
            order_cols = ", ".join(_resolve_aliases(o.sql(), alias_map) for o in order_node.expressions)
            cur = f"τ {order_cols} ({cur})"

        # 6. LIMIT (λ)
        limit_node = node.args.get("limit")
        if limit_node and limit_node.expression:
            cur = f"λ {limit_node.expression.sql()} ({cur})"

        return cur

    except Exception as e:
        return f"ERROR: {str(e)}"


def load_schemas(tables_path: str, format_style: str = "standard") -> dict:
    """Extract schema strings from Spider tables.json."""
    with open(tables_path, "r", encoding="utf-8") as f:
        schema_data = json.load(f)

    schemas = {}
    for db in schema_data:
        db_id = db["db_id"]
        table_names = db["table_names_original"]
        column_names = db["column_names_original"]

        formatted_tables = []
        for i, table_name in enumerate(table_names):
            cols = [col[1] for col in column_names if col[0] == i]
            if format_style == "legacy":
                formatted_tables.append(f"{table_name} {{ {', '.join(cols)} }}")
            else:
                formatted_tables.append(f"Table {table_name}: ({', '.join(cols)})")

        sep = " | " if format_style == "legacy" else "\n"
        schemas[db_id] = sep.join(formatted_tables)
    return schemas


def prepare_dataset(input_path: str, tables_path: str, output_path: str, schema_style: str = "standard"):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    schemas = load_schemas(tables_path, format_style=schema_style)

    ra_dataset = []
    for entry in data:
        db_id = entry["db_id"]
        ra_query = translate_to_ra(entry["query"])
        if ra_query.startswith("ERROR:"):
            continue

        schema_info = schemas.get(db_id, "Schema not found")
        input_block = (
            f"Question: {entry['question']}\n"
            f"Database: {db_id}\n"
            f"Schema: {schema_info}"
        )

        ra_dataset.append({
            "instruction": "Convert the natural language question to Relational Algebra.",
            "input": input_block,
            "output": ra_query,
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ra_dataset, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/train_spider.json")
    parser.add_argument("--tables", default="data/tables.json")
    parser.add_argument("--output", default="data/train_ra.json")
    parser.add_argument("--schema-style", choices=["standard", "legacy"], default="standard")
    args = parser.parse_args()

    prepare_dataset(args.input, args.tables, args.output, schema_style=args.schema_style)
    print(f"Dataset generated at {args.output} using {args.schema_style} schema format.")
