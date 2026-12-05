package db

import (
	"context"
	"database/sql"
	"testing"

	"ra-sql-agent/internal/config"

	_ "github.com/glebarez/go-sqlite"
)

func openTestSQLiteStore(t *testing.T) *Store {
	t.Helper()
	conn, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatalf("failed to open sqlite: %v", err)
	}
	t.Cleanup(func() { conn.Close() })

	cfg := config.DefaultConfig()
	cfg.Driver = "sqlite"
	cfg.Dialect = "sqlite"
	cfg.DBMaxRows = 2
	store := NewStoreWithDB(conn, cfg)
	if err := store.Seed(context.Background()); err != nil {
		t.Fatalf("Seed failed: %v", err)
	}
	return store
}

func TestValidateReadOnlySQL(t *testing.T) {
	valid := []string{
		"SELECT * FROM employees",
		"  WITH cte AS (SELECT id FROM departments) SELECT * FROM cte;",
		"SELECT name FROM employees WHERE status = 'DROP TABLE users' -- safe comment",
		"SELECT created_at, updated_by FROM employees /* block comment */",
	}
	for _, q := range valid {
		if err := ValidateReadOnlySQL(q); err != nil {
			t.Errorf("expected valid read-only SQL %q, got error: %v", q, err)
		}
	}

	invalid := []string{
		"",
		"   ",
		"DROP TABLE employees",
		"DELETE FROM employees WHERE id = 1",
		"INSERT INTO departments(name) VALUES ('HR')",
		"UPDATE employees SET salary = 0",
		"SELECT * FROM employees; DROP TABLE employees",
		"WITH x AS (DELETE FROM employees RETURNING *) SELECT * FROM x",
		"PRAGMA table_info(employees)",
	}
	for _, q := range invalid {
		if err := ValidateReadOnlySQL(q); err == nil {
			t.Errorf("expected error for unsafe SQL %q, got nil", q)
		}
	}
}

func TestStoreIntrospectExecuteExplainAndSample(t *testing.T) {
	store := openTestSQLiteStore(t)
	ctx := context.Background()

	schema, err := store.GetSchema(ctx)
	if err != nil {
		t.Fatalf("GetSchema failed: %v", err)
	}
	if len(schema.Tables) != 2 {
		t.Fatalf("expected 2 tables, got %d", len(schema.Tables))
	}
	emp := schema.FindTable("employees")
	if emp == nil || len(emp.ForeignKeys) == 0 {
		t.Fatalf("expected employees table with FK metadata, got %+v", emp)
	}

	// Row cap & []byte->string conversion
	rows, cols, truncated, err := store.ExecuteQuery(ctx, "SELECT name, salary FROM employees ORDER BY id")
	if err != nil {
		t.Fatalf("ExecuteQuery failed: %v", err)
	}
	if !truncated || len(rows) != 2 || len(cols) != 2 {
		t.Fatalf("expected truncated 2 rows, got %d (truncated=%v)", len(rows), truncated)
	}
	if rows[0]["name"] != "Alice" {
		t.Fatalf("expected Alice, got %#v", rows[0]["name"])
	}

	// Read-only block via ExecuteQuery
	if _, _, _, err := store.ExecuteQuery(ctx, "DELETE FROM employees"); err == nil {
		t.Fatal("expected read-only guard error on DELETE")
	}

	// EXPLAIN dry-run catches missing columns
	if _, err := store.ExplainQuery(ctx, "SELECT nonexistent_col FROM employees"); err == nil {
		t.Fatal("expected EXPLAIN error for unknown column")
	}
	plan, err := store.ExplainQuery(ctx, "SELECT name FROM employees WHERE salary > 70000")
	if err != nil || plan == "" {
		t.Fatalf("expected valid EXPLAIN output, got plan=%q err=%v", plan, err)
	}

	// Sample column values with whitelist enforcement
	vals, err := store.SampleColumnValues(ctx, "departments", "name", 5)
	if err != nil || len(vals) != 3 {
		t.Fatalf("expected 3 sampled department names, got %v (err=%v)", vals, err)
	}
	if _, err := store.SampleColumnValues(ctx, "departments; DROP TABLE departments", "name", 5); err == nil {
		t.Fatal("expected invalid table rejection")
	}
}
