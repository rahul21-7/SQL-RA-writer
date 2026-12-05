package algebra

import (
	"fmt"
	"strings"
)

// OpType represents the Relational Algebra operators supported by the compiler.
type OpType string

const (
	Projection OpType = "Project (π)"
	Selection  OpType = "Select (σ)"
	Join       OpType = "Join (⨝)"
	Aggregate  OpType = "Aggregate (γ)"
	Distinct   OpType = "Distinct (δ)"
	Sort       OpType = "Sort (τ)"
	Limit      OpType = "Limit (λ)"
	Rename     OpType = "Rename (ρ)"
	SetOp      OpType = "SetOp"
	Relation   OpType = "Table"
)

// RAExpression represents a single node in a Relational Algebra AST.
type RAExpression struct {
	Type      OpType
	Table     string        // Used when Type == Relation, or alias for Rename
	Columns   []string      // Used for Projection, Aggregation, or Sort keys
	Condition string        // Used for Selection, Join ON, Aggregate HAVING, or Limit count
	SetKind   string        // Used for SetOp: "UNION", "INTERSECT", "EXCEPT"
	Input     *RAExpression // Left (or only) child
	Right     *RAExpression // Right child — used for Join and SetOp
}

// String returns a human-readable mathematical RA expression.
func (e *RAExpression) String() string {
	if e == nil {
		return ""
	}
	switch e.Type {
	case Relation:
		return e.Table
	case Projection:
		return fmt.Sprintf("π %s (%s)", strings.Join(e.Columns, ", "), e.Input.String())
	case Selection:
		return fmt.Sprintf("σ %s (%s)", e.Condition, e.Input.String())
	case Aggregate:
		if e.Condition != "" {
			return fmt.Sprintf("γ %s HAVING %s (%s)", strings.Join(e.Columns, ", "), e.Condition, e.Input.String())
		}
		return fmt.Sprintf("γ %s (%s)", strings.Join(e.Columns, ", "), e.Input.String())
	case Distinct:
		return fmt.Sprintf("δ (%s)", e.Input.String())
	case Sort:
		return fmt.Sprintf("τ %s (%s)", strings.Join(e.Columns, ", "), e.Input.String())
	case Limit:
		return fmt.Sprintf("λ %s (%s)", e.Condition, e.Input.String())
	case Rename:
		return fmt.Sprintf("ρ %s (%s)", e.Table, e.Input.String())
	case Join:
		if e.Condition == "" {
			return fmt.Sprintf("(%s ⨝ %s)", e.Input.String(), e.Right.String())
		}
		return fmt.Sprintf("(%s ⨝_{%s} %s)", e.Input.String(), e.Condition, e.Right.String())
	case SetOp:
		sym := "∪"
		switch strings.ToUpper(e.SetKind) {
		case "INTERSECT":
			sym = "∩"
		case "EXCEPT":
			sym = "−"
		}
		return fmt.Sprintf("(%s %s %s)", e.Input.String(), sym, e.Right.String())
	default:
		return ""
	}
}
