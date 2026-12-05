package algebra

import (
	"fmt"
	"regexp"
	"strings"
)

type translateState struct {
	subCount int
}

func (ts *translateState) nextAlias() string {
	ts.subCount++
	if ts.subCount == 1 {
		return "sub"
	}
	return fmt.Sprintf("sub%d", ts.subCount)
}

// ToSource converts an RAExpression into a SQL FROM-clause source (table, join, or aliased subquery).
func (e *RAExpression) ToSource() string {
	return e.toSource(&translateState{})
}

func (e *RAExpression) toSource(ts *translateState) string {
	if e == nil {
		return ""
	}
	if e.Type == Relation {
		return e.Table
	}
	if e.Type == Join {
		return e.translateJoin(ts)
	}
	if e.Type == Rename && e.Input != nil {
		if e.Input.Type == Relation {
			return fmt.Sprintf("%s AS %s", e.Input.Table, e.Table)
		}
		return fmt.Sprintf("(%s) AS %s", e.Input.translate(ts), e.Table)
	}
	return fmt.Sprintf("(%s) AS %s", e.translate(ts), ts.nextAlias())
}

func (e *RAExpression) translateJoin(ts *translateState) string {
	left := e.Input.toSource(ts)
	right := e.Right.toSource(ts)
	if e.Condition == "" {
		return fmt.Sprintf("%s NATURAL JOIN %s", left, right)
	}
	return fmt.Sprintf("%s JOIN %s ON %s", left, right, stripTableAliasesOutsideQuotes(e.Condition))
}

func (e *RAExpression) translate(ts *translateState) string {
	if e == nil {
		return ""
	}
	switch e.Type {
	case Relation:
		return "SELECT * FROM " + e.Table

	case Join:
		return "SELECT * FROM " + e.translateJoin(ts)

	case Selection:
		condition := stripTableAliasesOutsideQuotes(e.Condition)
		return fmt.Sprintf("SELECT * FROM %s WHERE %s", e.Input.toSource(ts), condition)

	case Projection:
		cleaned := make([]string, len(e.Columns))
		for i, c := range e.Columns {
			cleaned[i] = stripTableAliasesOutsideQuotes(strings.TrimSpace(c))
		}
		return fmt.Sprintf("SELECT %s FROM %s", strings.Join(cleaned, ", "), e.Input.toSource(ts))

	case Distinct:
		if e.Input != nil && e.Input.Type == Projection {
			cleaned := make([]string, len(e.Input.Columns))
			for i, c := range e.Input.Columns {
				cleaned[i] = stripTableAliasesOutsideQuotes(strings.TrimSpace(c))
			}
			return fmt.Sprintf("SELECT DISTINCT %s FROM %s", strings.Join(cleaned, ", "), e.Input.Input.toSource(ts))
		}
		return fmt.Sprintf("SELECT DISTINCT * FROM %s", e.Input.toSource(ts))

	case Sort:
		cleaned := make([]string, len(e.Columns))
		for i, c := range e.Columns {
			cleaned[i] = stripTableAliasesOutsideQuotes(strings.TrimSpace(c))
		}
		if e.Input != nil && canAttachClause(e.Input) {
			return fmt.Sprintf("%s ORDER BY %s", e.Input.translate(ts), strings.Join(cleaned, ", "))
		}
		return fmt.Sprintf("SELECT * FROM %s ORDER BY %s", e.Input.toSource(ts), strings.Join(cleaned, ", "))

	case Limit:
		if e.Input != nil && canAttachClause(e.Input) {
			return fmt.Sprintf("%s LIMIT %s", e.Input.translate(ts), e.Condition)
		}
		return fmt.Sprintf("SELECT * FROM %s LIMIT %s", e.Input.toSource(ts), e.Condition)

	case Rename:
		if e.Input != nil && e.Input.Type == Relation {
			return fmt.Sprintf("SELECT * FROM %s AS %s", e.Input.Table, e.Table)
		}
		return fmt.Sprintf("SELECT * FROM (%s) AS %s", e.Input.translate(ts), e.Table)

	case SetOp:
		op := strings.ToUpper(e.SetKind)
		if op == "" {
			op = "UNION"
		}
		return fmt.Sprintf("(%s) %s (%s)", e.Input.translate(ts), op, e.Right.translate(ts))

	case Aggregate:
		return e.translateAggregate(ts)

	default:
		return ""
	}
}

func canAttachClause(e *RAExpression) bool {
	if e == nil {
		return false
	}
	switch e.Type {
	case Projection, Selection, Aggregate, Distinct, Sort, Relation, Join:
		return true
	default:
		return false
	}
}

func (e *RAExpression) translateAggregate(ts *translateState) string {
	var aggCols []string
	var groupCols []string

	aggRe := regexp.MustCompile(`(?i)\b(count|sum|avg|max|min)\s*\(`)

	for _, col := range e.Columns {
		trimmed := stripTableAliasesOutsideQuotes(strings.TrimSpace(col))
		if aggRe.MatchString(trimmed) {
			aggCols = append(aggCols, trimmed)
		} else {
			groupCols = append(groupCols, trimmed)
		}
	}

	allSelect := append(groupCols, aggCols...)
	selectClause := strings.Join(allSelect, ", ")
	if selectClause == "" {
		selectClause = "COUNT(*)"
	}

	q := fmt.Sprintf("SELECT %s FROM %s", selectClause, e.Input.toSource(ts))
	if len(groupCols) > 0 {
		q += " GROUP BY " + strings.Join(groupCols, ", ")
	}
	if e.Condition != "" {
		q += " HAVING " + stripTableAliasesOutsideQuotes(e.Condition)
	}
	return q
}

// ToSQL compiles the RAExpression AST into an executable SQL query string.
func (e *RAExpression) ToSQL() string {
	return e.translate(&translateState{})
}

var aliasRe = regexp.MustCompile(`(?i)\bT\d+\.`)

// stripTableAliasesOutsideQuotes removes Spider-style T1./T2. table aliases
// while preserving anything inside single or double quoted literals.
func stripTableAliasesOutsideQuotes(s string) string {
	var out strings.Builder
	var buf strings.Builder
	inSingle := false
	inDouble := false

	flushBuf := func() {
		if buf.Len() > 0 {
			out.WriteString(aliasRe.ReplaceAllString(buf.String(), ""))
			buf.Reset()
		}
	}

	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == '\'' && !inDouble {
			if !inSingle {
				flushBuf()
				inSingle = true
				out.WriteByte(c)
			} else {
				inSingle = false
				out.WriteByte(c)
			}
			continue
		}
		if c == '"' && !inSingle {
			if !inDouble {
				flushBuf()
				inDouble = true
				out.WriteByte(c)
			} else {
				inDouble = false
				out.WriteByte(c)
			}
			continue
		}
		if inSingle || inDouble {
			out.WriteByte(c)
		} else {
			buf.WriteByte(c)
		}
	}
	flushBuf()
	return out.String()
}
