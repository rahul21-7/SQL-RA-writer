package db

import (
	"context"
	"database/sql"
	"fmt"
	"strings"
)

// ColumnInfo describes a single database column.
type ColumnInfo struct {
	Name       string `json:"name"`
	Type       string `json:"type"`
	PrimaryKey bool   `json:"primary_key,omitempty"`
	Nullable   bool   `json:"nullable,omitempty"`
}

// ForeignKeyInfo describes a foreign key relationship from one table/column to another.
type ForeignKeyInfo struct {
	FromColumn string `json:"from_column"`
	ToTable    string `json:"to_table"`
	ToColumn   string `json:"to_column"`
}

// TableInfo describes a table, its columns, and its outgoing foreign keys.
type TableInfo struct {
	Name        string           `json:"name"`
	Columns     []ColumnInfo     `json:"columns"`
	ForeignKeys []ForeignKeyInfo `json:"foreign_keys,omitempty"`
}

// DatabaseSchema holds the full introspected metadata of a database.
type DatabaseSchema struct {
	Dialect string      `json:"dialect"`
	Tables  []TableInfo `json:"tables"`
}

// FindTable returns a pointer to the named TableInfo (case-insensitive) if found.
func (s *DatabaseSchema) FindTable(name string) *TableInfo {
	if s == nil {
		return nil
	}
	for i := range s.Tables {
		if strings.EqualFold(s.Tables[i].Name, name) {
			return &s.Tables[i]
		}
	}
	return nil
}

// FormatRich renders tables with column types, primary keys, and foreign keys for modern LLM prompts.
func (s *DatabaseSchema) FormatRich() string {
	return FormatTablesRich(s.Tables)
}

// FormatTablesRich renders a subset of tables with types, PKs, and FKs.
func FormatTablesRich(tables []TableInfo) string {
	if len(tables) == 0 {
		return "No tables found in database. Please seed the database first."
	}
	var sb strings.Builder
	for _, t := range tables {
		colParts := make([]string, 0, len(t.Columns))
		for _, c := range t.Columns {
			meta := c.Type
			if meta == "" {
				meta = "any"
			}
			if c.PrimaryKey {
				meta += ", PK"
			}
			colParts = append(colParts, fmt.Sprintf("%s [%s]", c.Name, meta))
		}
		sb.WriteString(fmt.Sprintf("Table %s: (%s)", t.Name, strings.Join(colParts, ", ")))
		if len(t.ForeignKeys) > 0 {
			fkParts := make([]string, 0, len(t.ForeignKeys))
			for _, fk := range t.ForeignKeys {
				fkParts = append(fkParts, fmt.Sprintf("%s -> %s.%s", fk.FromColumn, fk.ToTable, fk.ToColumn))
			}
			sb.WriteString(fmt.Sprintf(" | FKs: %s", strings.Join(fkParts, ", ")))
		}
		sb.WriteByte('\n')
	}
	return sb.String()
}

// FormatCompact renders the legacy "Table X: (col1, col2)" format for fine-tuned local models.
func (s *DatabaseSchema) FormatCompact() string {
	if s == nil || len(s.Tables) == 0 {
		return "No tables found in database. Please seed the database first."
	}
	var sb strings.Builder
	for _, t := range s.Tables {
		cols := make([]string, 0, len(t.Columns))
		for _, c := range t.Columns {
			cols = append(cols, c.Name)
		}
		sb.WriteString(fmt.Sprintf("Table %s: (%s)\n", t.Name, strings.Join(cols, ", ")))
	}
	return sb.String()
}

// IntrospectSchema extracts structured tables, columns, PKs, and FKs for postgres, mysql, or sqlite.
func IntrospectSchema(ctx context.Context, conn *sql.DB, dialect string) (*DatabaseSchema, error) {
	switch strings.ToLower(strings.TrimSpace(dialect)) {
	case "postgres":
		return introspectPostgres(ctx, conn)
	case "mysql":
		return introspectMySQL(ctx, conn)
	case "sqlite":
		return introspectSQLite(ctx, conn)
	default:
		return nil, fmt.Errorf("unknown dialect: %s", dialect)
	}
}

func introspectPostgres(ctx context.Context, conn *sql.DB) (*DatabaseSchema, error) {
	tableRows, err := conn.QueryContext(ctx, `
		SELECT table_name FROM information_schema.tables
		WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
		ORDER BY table_name`)
	if err != nil {
		return nil, err
	}
	defer tableRows.Close()

	var tableNames []string
	for tableRows.Next() {
		var name string
		if err := tableRows.Scan(&name); err == nil {
			tableNames = append(tableNames, name)
		}
	}
	if err := tableRows.Err(); err != nil {
		return nil, err
	}

	pkMap := map[string]map[string]bool{}
	pkRows, err := conn.QueryContext(ctx, `
		SELECT tc.table_name, kcu.column_name
		FROM information_schema.table_constraints tc
		JOIN information_schema.key_column_usage kcu
		  ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema
		WHERE tc.table_schema = 'public' AND tc.constraint_type = 'PRIMARY KEY'`)
	if err == nil {
		for pkRows.Next() {
			var t, c string
			if pkRows.Scan(&t, &c) == nil {
				if pkMap[t] == nil {
					pkMap[t] = map[string]bool{}
				}
				pkMap[t][c] = true
			}
		}
		pkRows.Close()
	}

	fkMap := map[string][]ForeignKeyInfo{}
	fkRows, err := conn.QueryContext(ctx, `
		SELECT kcu.table_name, kcu.column_name, ccu.table_name, ccu.column_name
		FROM information_schema.table_constraints tc
		JOIN information_schema.key_column_usage kcu
		  ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema
		JOIN information_schema.constraint_column_usage ccu
		  ON ccu.constraint_name = tc.constraint_name AND ccu.table_schema = tc.table_schema
		WHERE tc.table_schema = 'public' AND tc.constraint_type = 'FOREIGN KEY'`)
	if err == nil {
		for fkRows.Next() {
			var ft, fc, tt, tcName string
			if fkRows.Scan(&ft, &fc, &tt, &tcName) == nil {
				fkMap[ft] = append(fkMap[ft], ForeignKeyInfo{
					FromColumn: fc,
					ToTable:    tt,
					ToColumn:   tcName,
				})
			}
		}
		fkRows.Close()
	}

	schema := &DatabaseSchema{Dialect: "postgres"}
	for _, table := range tableNames {
		colRows, err := conn.QueryContext(ctx, `
			SELECT column_name, data_type, is_nullable
			FROM information_schema.columns
			WHERE table_schema = 'public' AND table_name = $1
			ORDER BY ordinal_position`, table)
		if err != nil {
			continue
		}
		var cols []ColumnInfo
		for colRows.Next() {
			var name, typ, nullable string
			if colRows.Scan(&name, &typ, &nullable) == nil {
				cols = append(cols, ColumnInfo{
					Name:       name,
					Type:       typ,
					PrimaryKey: pkMap[table][name],
					Nullable:   strings.EqualFold(nullable, "YES"),
				})
			}
		}
		colRows.Close()
		schema.Tables = append(schema.Tables, TableInfo{
			Name:        table,
			Columns:     cols,
			ForeignKeys: fkMap[table],
		})
	}
	return schema, nil
}

func introspectMySQL(ctx context.Context, conn *sql.DB) (*DatabaseSchema, error) {
	colRows, err := conn.QueryContext(ctx, `
		SELECT table_name, column_name, data_type, column_key, is_nullable
		FROM information_schema.columns
		WHERE table_schema = DATABASE()
		ORDER BY table_name, ordinal_position`)
	if err != nil {
		return nil, err
	}
	defer colRows.Close()

	tableIndex := map[string]int{}
	schema := &DatabaseSchema{Dialect: "mysql"}

	for colRows.Next() {
		var tbl, col, typ, key, nullable string
		if colRows.Scan(&tbl, &col, &typ, &key, &nullable) != nil {
			continue
		}
		idx, ok := tableIndex[tbl]
		if !ok {
			idx = len(schema.Tables)
			tableIndex[tbl] = idx
			schema.Tables = append(schema.Tables, TableInfo{Name: tbl})
		}
		schema.Tables[idx].Columns = append(schema.Tables[idx].Columns, ColumnInfo{
			Name:       col,
			Type:       typ,
			PrimaryKey: strings.EqualFold(key, "PRI"),
			Nullable:   strings.EqualFold(nullable, "YES"),
		})
	}
	if err := colRows.Err(); err != nil {
		return nil, err
	}

	fkRows, err := conn.QueryContext(ctx, `
		SELECT table_name, column_name, referenced_table_name, referenced_column_name
		FROM information_schema.key_column_usage
		WHERE table_schema = DATABASE() AND referenced_table_name IS NOT NULL`)
	if err == nil {
		for fkRows.Next() {
			var ft, fc, tt, tc string
			if fkRows.Scan(&ft, &fc, &tt, &tc) == nil {
				if idx, ok := tableIndex[ft]; ok {
					schema.Tables[idx].ForeignKeys = append(schema.Tables[idx].ForeignKeys, ForeignKeyInfo{
						FromColumn: fc,
						ToTable:    tt,
						ToColumn:   tc,
					})
				}
			}
		}
		fkRows.Close()
	}

	return schema, nil
}

func introspectSQLite(ctx context.Context, conn *sql.DB) (*DatabaseSchema, error) {
	tableRows, err := conn.QueryContext(ctx, `
		SELECT name FROM sqlite_master
		WHERE type='table' AND name NOT LIKE 'sqlite_%'
		ORDER BY name`)
	if err != nil {
		return nil, err
	}
	defer tableRows.Close()

	var tableNames []string
	for tableRows.Next() {
		var t string
		if tableRows.Scan(&t) == nil {
			tableNames = append(tableNames, t)
		}
	}
	if err := tableRows.Err(); err != nil {
		return nil, err
	}

	schema := &DatabaseSchema{Dialect: "sqlite"}
	for _, table := range tableNames {
		quoted, err := QuoteIdentifier("sqlite", table)
		if err != nil {
			continue
		}
		colRows, err := conn.QueryContext(ctx, fmt.Sprintf("PRAGMA table_info(%s)", quoted))
		if err != nil {
			continue
		}
		var cols []ColumnInfo
		for colRows.Next() {
			var cid int
			var name, typ string
			var notNull int
			var dflt sql.NullString
			var pk int
			if colRows.Scan(&cid, &name, &typ, &notNull, &dflt, &pk) == nil {
				cols = append(cols, ColumnInfo{
					Name:       name,
					Type:       typ,
					PrimaryKey: pk > 0,
					Nullable:   notNull == 0,
				})
			}
		}
		colRows.Close()

		var fks []ForeignKeyInfo
		fkRows, err := conn.QueryContext(ctx, fmt.Sprintf("PRAGMA foreign_key_list(%s)", quoted))
		if err == nil {
			for fkRows.Next() {
				var id, seq int
				var refTable, fromCol, toCol, onUpdate, onDelete, match string
				if fkRows.Scan(&id, &seq, &refTable, &fromCol, &toCol, &onUpdate, &onDelete, &match) == nil {
					fks = append(fks, ForeignKeyInfo{
						FromColumn: fromCol,
						ToTable:    refTable,
						ToColumn:   toCol,
					})
				}
			}
			fkRows.Close()
		}

		schema.Tables = append(schema.Tables, TableInfo{
			Name:        table,
			Columns:     cols,
			ForeignKeys: fks,
		})
	}
	return schema, nil
}
