package retrieval

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"ra-sql-agent/internal/db"
)

func TestRetrieveTablesWithFKExpansion(t *testing.T) {
	schema := &db.DatabaseSchema{
		Dialect: "postgres",
		Tables: []db.TableInfo{
			{
				Name: "employees",
				Columns: []db.ColumnInfo{
					{Name: "id", Type: "integer", PrimaryKey: true},
					{Name: "name", Type: "text"},
					{Name: "salary", Type: "numeric"},
					{Name: "dept_id", Type: "integer"},
				},
				ForeignKeys: []db.ForeignKeyInfo{
					{FromColumn: "dept_id", ToTable: "departments", ToColumn: "id"},
				},
			},
			{
				Name: "departments",
				Columns: []db.ColumnInfo{
					{Name: "id", Type: "integer", PrimaryKey: true},
					{Name: "name", Type: "text"},
				},
			},
			{
				Name: "audit_logs",
				Columns: []db.ColumnInfo{
					{Name: "id", Type: "integer", PrimaryKey: true},
					{Name: "event", Type: "text"},
				},
			},
			{
				Name: "invoices",
				Columns: []db.ColumnInfo{
					{Name: "id", Type: "integer", PrimaryKey: true},
					{Name: "amount", Type: "numeric"},
				},
			},
		},
	}

	r := NewRetriever(EmbeddingConfig{})
	got := r.RetrieveTables(context.Background(), "What is the average salary of employees?", schema, 1)

	foundEmp := false
	foundDept := false
	for _, tbl := range got {
		if tbl.Name == "employees" {
			foundEmp = true
		}
		if tbl.Name == "departments" {
			foundDept = true
		}
	}
	if !foundEmp {
		t.Fatalf("expected 'employees' in retrieved tables, got %+v", got)
	}
	if !foundDept {
		t.Fatalf("expected 1-hop FK neighbor 'departments' in retrieved tables, got %+v", got)
	}
}

func TestRetrieveTablesWithEmbeddings(t *testing.T) {
	embServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Input string `json:"input"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)

		vec := []float64{0.0, 1.0}
		if strings.HasPrefix(req.Input, "employees") || strings.HasPrefix(req.Input, "compensation") {
			vec = []float64{1.0, 0.0}
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"data": []map[string]interface{}{{"embedding": vec}},
		})
	}))
	defer embServer.Close()

	schema := &db.DatabaseSchema{
		Tables: []db.TableInfo{
			{Name: "audit_logs", Columns: []db.ColumnInfo{{Name: "id", Type: "int"}}},
			{Name: "employees", Columns: []db.ColumnInfo{{Name: "salary", Type: "numeric"}}},
		},
	}

	r := NewRetriever(EmbeddingConfig{
		BaseURL: embServer.URL,
		APIKey:  "test-key",
		Model:   "text-embedding-3-small",
	})
	got := r.RetrieveTables(context.Background(), "compensation staff earnings", schema, 1)
	if len(got) != 1 || got[0].Name != "employees" {
		t.Fatalf("expected semantic embedding boost to rank employees first, got %+v", got)
	}
}
