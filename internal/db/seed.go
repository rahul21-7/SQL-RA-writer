package db

import (
	"context"
	"database/sql"
	"fmt"
	"strings"
)

// SeedSampleData populates the database with a standard Office schema for testing.
func SeedSampleData(conn *sql.DB, cfg *Config) error {
	dialect := ""
	if cfg != nil {
		dialect = cfg.Dialect
	}
	return SeedSampleDataContext(context.Background(), conn, dialect)
}

// SeedSampleDataContext populates PostgreSQL, MySQL, or SQLite with a sample Office schema.
func SeedSampleDataContext(ctx context.Context, conn *sql.DB, dialect string) error {
	var statements []string

	switch strings.ToLower(strings.TrimSpace(dialect)) {
	case "postgres":
		statements = []string{
			`DROP TABLE IF EXISTS employees CASCADE`,
			`DROP TABLE IF EXISTS departments CASCADE`,
			`CREATE TABLE departments (
				id SERIAL PRIMARY KEY,
				name TEXT NOT NULL
			)`,
			`CREATE TABLE employees (
				id SERIAL PRIMARY KEY,
				name TEXT NOT NULL,
				salary NUMERIC,
				dept_id INTEGER REFERENCES departments(id)
			)`,
			`INSERT INTO departments (name) VALUES ('Engineering'), ('Marketing'), ('Sales')`,
			`INSERT INTO employees (name, salary, dept_id) VALUES
				('Alice', 90000, 1),
				('Bob', 80000, 1),
				('Charlie', 70000, 2),
				('David', 65000, 3)`,
		}
	case "sqlite":
		statements = []string{
			`PRAGMA foreign_keys = ON`,
			`DROP TABLE IF EXISTS employees`,
			`DROP TABLE IF EXISTS departments`,
			`CREATE TABLE departments (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				name TEXT NOT NULL
			)`,
			`CREATE TABLE employees (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				name TEXT NOT NULL,
				salary REAL,
				dept_id INTEGER REFERENCES departments(id)
			)`,
			`INSERT INTO departments (name) VALUES ('Engineering'), ('Marketing'), ('Sales')`,
			`INSERT INTO employees (name, salary, dept_id) VALUES
				('Alice', 90000, 1),
				('Bob', 80000, 1),
				('Charlie', 70000, 2),
				('David', 65000, 3)`,
		}
	case "mysql":
		statements = []string{
			`DROP TABLE IF EXISTS employees`,
			`DROP TABLE IF EXISTS departments`,
			`CREATE TABLE departments (
				id INT AUTO_INCREMENT PRIMARY KEY,
				name VARCHAR(255) NOT NULL
			)`,
			`CREATE TABLE employees (
				id INT AUTO_INCREMENT PRIMARY KEY,
				name VARCHAR(255) NOT NULL,
				salary DECIMAL(12,2),
				dept_id INT,
				FOREIGN KEY (dept_id) REFERENCES departments(id)
			)`,
			`INSERT INTO departments (name) VALUES ('Engineering'), ('Marketing'), ('Sales')`,
			`INSERT INTO employees (name, salary, dept_id) VALUES
				('Alice', 90000, 1),
				('Bob', 80000, 1),
				('Charlie', 70000, 2),
				('David', 65000, 3)`,
		}
	default:
		return fmt.Errorf("seeding not supported for dialect: %s", dialect)
	}

	for _, stmt := range statements {
		if _, err := conn.ExecContext(ctx, stmt); err != nil {
			return fmt.Errorf("seed statement failed (%w): %s", err, stmt)
		}
	}
	return nil
}
