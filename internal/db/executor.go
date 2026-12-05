package db

import (
	"context"
	"database/sql"
	"fmt"
	"regexp"
	"strings"

	"ra-sql-agent/internal/config"

	_ "github.com/glebarez/go-sqlite"
	_ "github.com/go-sql-driver/mysql"
	_ "github.com/jackc/pgx/v5/stdlib"
)

// Config holds database connection settings (kept for backwards compatibility).
type Config struct {
	Driver  string `json:"driver"`  // "postgres", "mysql", or "sqlite"
	DSN     string `json:"dsn"`     // connection string
	Dialect string `json:"dialect"` // "postgres", "mysql", or "sqlite"
}

// LoadConfig reads config.json from path or falls back to environment variables / SQLite default.
func LoadConfig(path string) (*Config, error) {
	cfg, err := config.Load(path)
	if err != nil {
		return nil, err
	}
	return &Config{
		Driver:  cfg.Driver,
		DSN:     cfg.DSN,
		Dialect: cfg.Dialect,
	}, nil
}

// Connect opens and verifies a database connection using config.json or environment variables.
func Connect() (*sql.DB, *Config, error) {
	cfg, err := LoadConfig("./config.json")
	if err != nil {
		return nil, nil, err
	}
	driverName := cfg.Driver
	if driverName == "postgres" {
		driverName = "pgx"
	}
	conn, err := sql.Open(driverName, cfg.DSN)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to open %s: %v", cfg.Driver, err)
	}
	if err := conn.Ping(); err != nil {
		conn.Close()
		return nil, nil, fmt.Errorf("cannot reach %s database: %v", cfg.Driver, err)
	}
	return conn, cfg, nil
}

// OpenDB opens a connection using config.json, falling back to a Spider SQLite file.
func OpenDB(sqlitePath string) (*sql.DB, *Config, error) {
	conn, cfg, err := Connect()
	if err != nil {
		conn2, err2 := sql.Open("sqlite", sqlitePath)
		if err2 != nil {
			return nil, nil, fmt.Errorf("failed to open SQLite fallback %s: %v", sqlitePath, err2)
		}
		return conn2, &Config{Driver: "sqlite", Dialect: "sqlite"}, nil
	}
	return conn, cfg, nil
}

// DiscoverSchema introspects the connected database and returns a human-readable schema string.
func DiscoverSchema(conn *sql.DB, cfg *Config) (string, error) {
	schema, err := IntrospectSchema(context.Background(), conn, cfg.Dialect)
	if err != nil {
		return "", err
	}
	return schema.FormatCompact(), nil
}

// ExecuteQuery runs a SQL query and returns rows as a slice of maps.
func ExecuteQuery(conn *sql.DB, cfg *Config, query string) ([]map[string]interface{}, []string, error) {
	appCfg := config.DefaultConfig()
	if cfg != nil {
		appCfg.Driver = cfg.Driver
		appCfg.DSN = cfg.DSN
		appCfg.Dialect = cfg.Dialect
	}
	store := NewStoreWithDB(conn, appCfg)
	rows, cols, _, err := store.ExecuteQuery(context.Background(), query)
	return rows, cols, err
}

// PrintResults prints query results as a formatted table.
func PrintResults(results []map[string]interface{}, cols []string) {
	if len(results) == 0 {
		fmt.Println("  (no rows returned)")
		return
	}
	fmt.Printf("\n%-20s\n", "--- RESULT ---")
	for _, col := range cols {
		fmt.Printf("%-20s", strings.ToUpper(col))
	}
	fmt.Println("\n" + strings.Repeat("-", len(cols)*20))
	for _, row := range results {
		for _, col := range cols {
			val := row[col]
			if val == nil {
				fmt.Printf("%-20s", "NULL")
			} else {
				fmt.Printf("%-20v", val)
			}
		}
		fmt.Println()
	}
	fmt.Printf("  (%d rows)\n", len(results))
}

// ExecuteAndPrint runs a SQL query and prints results — kept for Spider fallback.
func ExecuteAndPrint(sqlitePath string, query string) error {
	conn, cfg, err := OpenDB(sqlitePath)
	if err != nil {
		return err
	}
	defer conn.Close()
	results, cols, err := ExecuteQuery(conn, cfg, query)
	if err != nil {
		return err
	}
	PrintResults(results, cols)
	return nil
}

var subAliasRe = regexp.MustCompile(`(?i)\bAS\s+sub\b`)

// NormalizeSQL deduplicates repeated "AS sub" aliases for MySQL/PostgreSQL compatibility.
func NormalizeSQL(query string, dialect string) string {
	switch strings.ToLower(dialect) {
	case "mysql", "postgres":
		count := 0
		return subAliasRe.ReplaceAllStringFunc(query, func(_ string) string {
			count++
			if count == 1 {
				return "AS sub"
			}
			return fmt.Sprintf("AS sub%d", count)
		})
	default:
		return query
	}
}
