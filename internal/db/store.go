package db

import (
	"context"
	"database/sql"
	"fmt"
	"strings"
	"sync"
	"time"

	"ra-sql-agent/internal/config"
)

// Store manages a pooled *sql.DB connection, cached schema introspection,
// read-only SQL execution guardrails, and query explanation/sampling helpers.
type Store struct {
	db      *sql.DB
	cfg     *config.Config
	mu      sync.RWMutex
	cached  *DatabaseSchema
	cacheAt time.Time
}

// NewStore opens a pooled connection from Config and verifies reachability.
func NewStore(cfg *config.Config) (*Store, error) {
	if cfg == nil {
		return nil, fmt.Errorf("nil config")
	}
	driverName := cfg.Driver
	if driverName == "postgres" {
		driverName = "pgx"
	}
	conn, err := sql.Open(driverName, cfg.DSN)
	if err != nil {
		return nil, fmt.Errorf("failed to open %s: %w", cfg.Driver, err)
	}
	conn.SetMaxOpenConns(cfg.DBMaxOpenConns)
	conn.SetMaxIdleConns(cfg.DBMaxIdleConns)
	if cfg.DBConnMaxLifetimeSec > 0 {
		conn.SetConnMaxLifetime(time.Duration(cfg.DBConnMaxLifetimeSec) * time.Second)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := conn.PingContext(ctx); err != nil {
		conn.Close()
		return nil, fmt.Errorf("cannot reach %s database: %w", cfg.Driver, err)
	}

	return &Store{db: conn, cfg: cfg}, nil
}

// NewStoreWithDB wraps an already-open *sql.DB (useful for unit/integration tests).
func NewStoreWithDB(conn *sql.DB, cfg *config.Config) *Store {
	if cfg == nil {
		cfg = config.DefaultConfig()
	}
	return &Store{db: conn, cfg: cfg}
}

// Close closes the underlying database pool.
func (s *Store) Close() error {
	if s == nil || s.db == nil {
		return nil
	}
	return s.db.Close()
}

// Ping verifies database connectivity.
func (s *Store) Ping(ctx context.Context) error {
	if s == nil || s.db == nil {
		return fmt.Errorf("database store not initialized")
	}
	return s.db.PingContext(ctx)
}

// Dialect returns the configured SQL dialect.
func (s *Store) Dialect() string {
	if s == nil || s.cfg == nil {
		return "sqlite"
	}
	return s.cfg.Dialect
}

// InvalidateSchema clears the cached schema so the next call re-introspects the DB.
func (s *Store) InvalidateSchema() {
	s.mu.Lock()
	s.cached = nil
	s.cacheAt = time.Time{}
	s.mu.Unlock()
}

// GetSchema returns the cached DatabaseSchema or introspects the DB when expired.
func (s *Store) GetSchema(ctx context.Context) (*DatabaseSchema, error) {
	if s == nil || s.db == nil {
		return nil, fmt.Errorf("database store not initialized")
	}
	ttl := time.Duration(s.cfg.SchemaCacheTTLSec) * time.Second

	s.mu.RLock()
	if s.cached != nil && (ttl <= 0 || time.Since(s.cacheAt) < ttl) {
		cached := s.cached
		s.mu.RUnlock()
		return cached, nil
	}
	s.mu.RUnlock()

	schema, err := IntrospectSchema(ctx, s.db, s.cfg.Dialect)
	if err != nil {
		return nil, err
	}

	s.mu.Lock()
	s.cached = schema
	s.cacheAt = time.Now()
	s.mu.Unlock()
	return schema, nil
}

// Seed executes sample schema & data setup and invalidates the schema cache.
func (s *Store) Seed(ctx context.Context) error {
	if err := SeedSampleDataContext(ctx, s.db, s.cfg.Dialect); err != nil {
		return err
	}
	s.InvalidateSchema()
	return nil
}

// ExecuteQuery runs a query with read-only guardrails (unless DBAllowWrite=true),
// timeout enforcement, row cap, and []byte->string normalization.
func (s *Store) ExecuteQuery(ctx context.Context, query string) ([]map[string]interface{}, []string, bool, error) {
	if s == nil || s.db == nil {
		return nil, nil, false, fmt.Errorf("database store not initialized")
	}
	if !s.cfg.DBAllowWrite {
		if err := ValidateReadOnlySQL(query); err != nil {
			return nil, nil, false, err
		}
	}

	query = NormalizeSQL(query, s.cfg.Dialect)
	timeout := time.Duration(s.cfg.DBQueryTimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = 15 * time.Second
	}
	qctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	rows, err := s.db.QueryContext(qctx, query)
	if err != nil {
		return nil, nil, false, fmt.Errorf("query failed: %w", err)
	}
	defer rows.Close()

	cols, err := rows.Columns()
	if err != nil {
		return nil, nil, false, err
	}

	maxRows := s.cfg.DBMaxRows
	if maxRows <= 0 {
		maxRows = 500
	}

	results := make([]map[string]interface{}, 0)
	truncated := false
	for rows.Next() {
		if len(results) >= maxRows {
			truncated = true
			break
		}
		rawCols := make([]interface{}, len(cols))
		ptrs := make([]interface{}, len(cols))
		for i := range rawCols {
			ptrs[i] = &rawCols[i]
		}
		if err := rows.Scan(ptrs...); err != nil {
			return nil, nil, false, err
		}
		row := make(map[string]interface{}, len(cols))
		for i, col := range cols {
			if b, ok := rawCols[i].([]byte); ok {
				row[col] = string(b)
			} else {
				row[col] = rawCols[i]
			}
		}
		results = append(results, row)
	}
	if err := rows.Err(); err != nil {
		return nil, nil, false, err
	}
	return results, cols, truncated, nil
}

// ExplainQuery validates a read-only SQL query and runs EXPLAIN against the database
// to verify table/column resolution and syntax without returning full result sets.
func (s *Store) ExplainQuery(ctx context.Context, query string) (string, error) {
	if s == nil || s.db == nil {
		return "", fmt.Errorf("database store not initialized")
	}
	if err := ValidateReadOnlySQL(query); err != nil {
		return "", err
	}
	query = NormalizeSQL(query, s.cfg.Dialect)
	clean := strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(query), ";"))

	explainSQL := "EXPLAIN " + clean
	if strings.EqualFold(s.cfg.Dialect, "sqlite") {
		explainSQL = "EXPLAIN QUERY PLAN " + clean
	}

	qctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	rows, err := s.db.QueryContext(qctx, explainSQL)
	if err != nil {
		return "", err
	}
	defer rows.Close()

	cols, err := rows.Columns()
	if err != nil {
		return "", err
	}
	var lines []string
	for rows.Next() {
		raw := make([]interface{}, len(cols))
		ptrs := make([]interface{}, len(cols))
		for i := range raw {
			ptrs[i] = &raw[i]
		}
		if err := rows.Scan(ptrs...); err != nil {
			continue
		}
		parts := make([]string, 0, len(cols))
		for _, v := range raw {
			if b, ok := v.([]byte); ok {
				parts = append(parts, string(b))
			} else if v != nil {
				parts = append(parts, fmt.Sprintf("%v", v))
			}
		}
		lines = append(lines, strings.Join(parts, " | "))
	}
	return strings.Join(lines, "\n"), rows.Err()
}

// SampleColumnValues returns distinct non-null sample values for a whitelisted table and column.
func (s *Store) SampleColumnValues(ctx context.Context, tableName, columnName string, limit int) ([]string, error) {
	if limit <= 0 || limit > 25 {
		limit = 10
	}
	schema, err := s.GetSchema(ctx)
	if err != nil {
		return nil, err
	}
	tbl := schema.FindTable(tableName)
	if tbl == nil {
		return nil, fmt.Errorf("table %q not found in schema", tableName)
	}
	var matchedCol string
	for _, c := range tbl.Columns {
		if strings.EqualFold(c.Name, columnName) {
			matchedCol = c.Name
			break
		}
	}
	if matchedCol == "" {
		return nil, fmt.Errorf("column %q not found in table %q", columnName, tbl.Name)
	}

	qt, err := QuoteIdentifier(s.cfg.Dialect, tbl.Name)
	if err != nil {
		return nil, err
	}
	qc, err := QuoteIdentifier(s.cfg.Dialect, matchedCol)
	if err != nil {
		return nil, err
	}

	q := fmt.Sprintf("SELECT DISTINCT %s FROM %s WHERE %s IS NOT NULL LIMIT %d", qc, qt, qc, limit)
	qctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	rows, err := s.db.QueryContext(qctx, q)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var values []string
	for rows.Next() {
		var val interface{}
		if err := rows.Scan(&val); err != nil {
			continue
		}
		if b, ok := val.([]byte); ok {
			values = append(values, string(b))
		} else if val != nil {
			values = append(values, fmt.Sprintf("%v", val))
		}
	}
	return values, rows.Err()
}
