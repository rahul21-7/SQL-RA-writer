package algebra

import (
	"strings"
	"testing"
)

func TestParseAndTranslateOperators(t *testing.T) {
	tests := []struct {
		name      string
		ra        string
		wantSQL   string
		wantError bool
	}{
		{
			name:    "simple projection and quoted string selection",
			ra:      `π name, salary (σ born_state = 'Alabama' (head))`,
			wantSQL: `SELECT name, salary FROM (SELECT * FROM head WHERE born_state = 'Alabama') AS sub`,
		},
		{
			name:    "strips spider aliases outside quotes",
			ra:      `π T1.name, T2.title (σ T1.city = 'T1.London' (employees ⨝_{employees.dept_id = departments.id} departments))`,
			wantSQL: `SELECT name, title FROM (SELECT * FROM employees JOIN departments ON employees.dept_id = departments.id WHERE city = 'T1.London') AS sub`,
		},
		{
			name:    "aggregation with group by and having",
			ra:      `γ dept_id, count(*) HAVING count(*) > 2 (employees)`,
			wantSQL: `SELECT dept_id, count(*) FROM employees GROUP BY dept_id HAVING count(*) > 2`,
		},
		{
			name:    "distinct projection",
			ra:      `δ (π born_state (head))`,
			wantSQL: `SELECT DISTINCT born_state FROM head`,
		},
		{
			name:    "sort and limit attached cleanly",
			ra:      `λ 5 (τ salary DESC (π name, salary (employees)))`,
			wantSQL: `SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 5`,
		},
		{
			name:    "nested subqueries get unique aliases",
			ra:      `π name (σ salary > 50000 (π name, salary (employees)))`,
			wantSQL: `SELECT name FROM (SELECT * FROM (SELECT name, salary FROM employees) AS sub WHERE salary > 50000) AS sub2`,
		},
		{
			name:    "multi-way natural join",
			ra:      `π creation (department ⨝ management ⨝ head)`,
			wantSQL: `SELECT creation FROM department NATURAL JOIN management NATURAL JOIN head`,
		},
		{
			name:    "union set operation",
			ra:      `(π name (employees)) ∪ (π name (departments))`,
			wantSQL: `(SELECT name FROM employees) UNION (SELECT name FROM departments)`,
		},
		{
			name:      "unbalanced parentheses rejected in strict mode",
			ra:        `π name (σ age > 10 (head)`,
			wantError: true,
		},
		{
			name:      "invalid limit rejected",
			ra:        `λ abc (head)`,
			wantError: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			expr, err := ParseRAStrict(tc.ra)
			if tc.wantError {
				if err == nil {
					t.Fatalf("expected error for %q, got nil (AST=%s)", tc.ra, expr.String())
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error parsing %q: %v", tc.ra, err)
			}
			gotSQL := expr.ToSQL()
			if gotSQL != tc.wantSQL {
				t.Fatalf("SQL mismatch:\n got: %s\nwant: %s", gotSQL, tc.wantSQL)
			}
		})
	}
}

func TestParseRABackwardsCompatiblePrefix(t *testing.T) {
	expr := ParseRA("RA: γ count(*) (employees)")
	if expr == nil {
		t.Fatal("expected non-nil AST")
	}
	sql := expr.ToSQL()
	if !strings.Contains(sql, "SELECT count(*) FROM employees") {
		t.Fatalf("unexpected SQL: %s", sql)
	}
}
