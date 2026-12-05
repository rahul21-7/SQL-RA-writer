package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"ra-sql-agent/internal/algebra"
	"ra-sql-agent/internal/db"
)

// ToolTraceEntry records a single tool invocation executed during an agentic query loop.
type ToolTraceEntry struct {
	Step   int    `json:"step"`
	Tool   string `json:"tool"`
	Args   string `json:"args"`
	Result string `json:"result"`
	OK     bool   `json:"ok"`
}

func agentTools() []ToolDefinition {
	return []ToolDefinition{
		{
			Name:        "list_tables",
			Description: "List all available table names in the connected database.",
			Parameters: map[string]interface{}{
				"type":       "object",
				"properties": map[string]interface{}{},
			},
		},
		{
			Name:        "get_table_schema",
			Description: "Return detailed columns, data types, primary keys, and foreign keys for one or more tables.",
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"tables": map[string]interface{}{
						"type":        "array",
						"items":       map[string]interface{}{"type": "string"},
						"description": "List of table names to inspect.",
					},
				},
				"required": []string{"tables"},
			},
		},
		{
			Name:        "sample_column_values",
			Description: "Inspect up to 10 distinct non-null sample values from a table column (helpful for exact string filters).",
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"table":  map[string]interface{}{"type": "string"},
					"column": map[string]interface{}{"type": "string"},
				},
				"required": []string{"table", "column"},
			},
		},
		{
			Name:        "validate_ra",
			Description: "Compile a Relational Algebra expression to SQL, verify read-only safety, and dry-run EXPLAIN against the database. Always call this before returning your final answer.",
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"ra": map[string]interface{}{
						"type":        "string",
						"description": "The Relational Algebra expression to parse, compile, and validate.",
					},
				},
				"required": []string{"ra"},
			},
		},
	}
}

type toolExecutor struct {
	store  *db.Store
	schema *db.DatabaseSchema
}

func (te *toolExecutor) execute(ctx context.Context, name, rawArgs string) (string, bool) {
	switch name {
	case "list_tables":
		if te.schema == nil || len(te.schema.Tables) == 0 {
			return `{"tables":[]}`, true
		}
		names := make([]string, 0, len(te.schema.Tables))
		for _, t := range te.schema.Tables {
			names = append(names, t.Name)
		}
		b, _ := json.Marshal(map[string]interface{}{"tables": names})
		return string(b), true

	case "get_table_schema":
		var args struct {
			Tables []string `json:"tables"`
		}
		if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
			return errJSON("invalid arguments: " + err.Error()), false
		}
		if te.schema == nil {
			return errJSON("schema unavailable"), false
		}
		var found []db.TableInfo
		var missing []string
		for _, name := range args.Tables {
			if t := te.schema.FindTable(name); t != nil {
				found = append(found, *t)
			} else {
				missing = append(missing, name)
			}
		}
		resp := map[string]interface{}{
			"schema":  db.FormatTablesRich(found),
			"missing": missing,
		}
		b, _ := json.Marshal(resp)
		return string(b), len(missing) == 0

	case "sample_column_values":
		var args struct {
			Table  string `json:"table"`
			Column string `json:"column"`
		}
		if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
			return errJSON("invalid arguments: " + err.Error()), false
		}
		if te.store == nil {
			return errJSON("database sampling unavailable without connected store"), false
		}
		vals, err := te.store.SampleColumnValues(ctx, args.Table, args.Column, 10)
		if err != nil {
			return errJSON(err.Error()), false
		}
		b, _ := json.Marshal(map[string]interface{}{
			"table":  args.Table,
			"column": args.Column,
			"values": vals,
		})
		return string(b), true

	case "validate_ra":
		var args struct {
			RA string `json:"ra"`
		}
		if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
			return errJSON("invalid arguments: " + err.Error()), false
		}
		expr, err := algebra.ParseRAStrict(args.RA)
		if err != nil {
			return errJSON("RA parse error: " + err.Error()), false
		}
		sqlStr := expr.ToSQL()
		if err := db.ValidateReadOnlySQL(sqlStr); err != nil {
			return errJSON("SQL safety error: " + err.Error()), false
		}
		plan := ""
		if te.store != nil {
			sqlStr = db.NormalizeSQL(sqlStr, te.store.Dialect())
			explainOut, err := te.store.ExplainQuery(ctx, sqlStr)
			if err != nil {
				return errJSON(fmt.Sprintf("SQL EXPLAIN failed for %q: %v", sqlStr, err)), false
			}
			plan = explainOut
		}
		b, _ := json.Marshal(map[string]interface{}{
			"valid":         true,
			"normalized_ra": expr.String(),
			"sql":           sqlStr,
			"explain":       plan,
		})
		return string(b), true

	default:
		return errJSON("unknown tool: " + strings.TrimSpace(name)), false
	}
}

func errJSON(msg string) string {
	b, _ := json.Marshal(map[string]interface{}{
		"valid": false,
		"error": msg,
	})
	return string(b)
}
