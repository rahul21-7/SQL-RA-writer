package algebra

import (
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"
)

// ParseRA parses a Relational Algebra string into an RAExpression tree.
// Returns nil on empty input or an approximate Relation node if malformed (backwards compatible).
func ParseRA(input string) *RAExpression {
	expr, err := ParseRAStrict(input)
	if err != nil {
		trimmed := strings.TrimSpace(input)
		if trimmed == "" {
			return nil
		}
		return &RAExpression{Type: Relation, Table: formatTableSource(trimmed)}
	}
	return expr
}

// ParseRAStrict parses a Relational Algebra string into an RAExpression tree
// and returns a descriptive error if the syntax is invalid or unbalanced.
func ParseRAStrict(input string) (*RAExpression, error) {
	input = strings.TrimSpace(input)
	input = strings.TrimPrefix(input, "RA:")
	input = strings.TrimSpace(input)
	if input == "" {
		return nil, fmt.Errorf("empty relational algebra expression")
	}

	if err := validateBalancedParens(input); err != nil {
		return nil, err
	}

	return parseExpr(input)
}

func parseExpr(input string) (*RAExpression, error) {
	input = stripOuterParens(strings.TrimSpace(input))
	if input == "" {
		return nil, fmt.Errorf("empty sub-expression")
	}

	// 1. Check top-level binary set operators (∪, ∩, −) outside parentheses/quotes.
	if left, op, right, ok := splitTopLevelSetOp(input); ok {
		lExpr, err := parseExpr(left)
		if err != nil {
			return nil, fmt.Errorf("left side of %s: %w", op, err)
		}
		rExpr, err := parseExpr(right)
		if err != nil {
			return nil, fmt.Errorf("right side of %s: %w", op, err)
		}
		return &RAExpression{
			Type:    SetOp,
			SetKind: op,
			Input:   lExpr,
			Right:   rExpr,
		}, nil
	}

	// 2. Check top-level join operator (⨝) outside parentheses/quotes.
	if left, cond, right, ok := splitTopLevelJoin(input); ok {
		lExpr, err := parseExpr(left)
		if err != nil {
			return nil, fmt.Errorf("left side of join: %w", err)
		}
		rExpr, err := parseExpr(right)
		if err != nil {
			return nil, fmt.Errorf("right side of join: %w", err)
		}
		return &RAExpression{
			Type:      Join,
			Condition: strings.TrimSpace(cond),
			Input:     lExpr,
			Right:     rExpr,
		}, nil
	}

	// 3. Check leading unary RA operator (γ, σ, π, δ, τ, λ, ρ).
	r, rLen := utf8.DecodeRuneInString(input)
	if isUnaryOp(r) {
		structuralParen := findStructuralParen(input, rLen)
		if structuralParen == -1 {
			return nil, fmt.Errorf("missing body parentheses for operator %c in %q", r, input)
		}
		lastParen := findMatchingParen(input, structuralParen)
		if lastParen == -1 {
			return nil, fmt.Errorf("unclosed parenthesis for operator %c", r)
		}
		// Reject trailing tokens outside the structural wrapper unless whitespace.
		if trailing := strings.TrimSpace(input[lastParen+1:]); trailing != "" {
			return nil, fmt.Errorf("unexpected trailing tokens %q after %c(...)", trailing, r)
		}

		rawHeader := strings.TrimSpace(input[rLen:structuralParen])
		header := cleanHeader(rawHeader)
		body := strings.TrimSpace(input[structuralParen+1 : lastParen])
		if body == "" {
			return nil, fmt.Errorf("empty body for operator %c", r)
		}

		child, err := parseExpr(body)
		if err != nil {
			return nil, err
		}

		switch r {
		case 'γ':
			colsPart, havingPart := splitHaving(header)
			return &RAExpression{
				Type:      Aggregate,
				Columns:   splitColumns(colsPart),
				Condition: havingPart,
				Input:     child,
			}, nil
		case 'σ':
			if header == "" || header == "*" {
				header = "1=1"
			}
			return &RAExpression{Type: Selection, Condition: header, Input: child}, nil
		case 'π':
			return &RAExpression{Type: Projection, Columns: splitColumns(header), Input: child}, nil
		case 'δ':
			return &RAExpression{Type: Distinct, Input: child}, nil
		case 'τ':
			if header == "" {
				return nil, fmt.Errorf("sort operator τ requires at least one column")
			}
			return &RAExpression{Type: Sort, Columns: splitColumns(header), Input: child}, nil
		case 'λ':
			n, err := strconv.Atoi(strings.TrimSpace(header))
			if err != nil || n <= 0 {
				return nil, fmt.Errorf("limit operator λ requires a positive integer, got %q", header)
			}
			return &RAExpression{Type: Limit, Condition: strconv.Itoa(n), Input: child}, nil
		case 'ρ':
			if header == "" {
				return nil, fmt.Errorf("rename operator ρ requires an alias")
			}
			return &RAExpression{Type: Rename, Table: header, Input: child}, nil
		}
	}

	// 4. Base case: plain table / relation name (must not contain unbalanced operators).
	if strings.ContainsAny(input, "γσπδτλρ∪∩−") {
		return nil, fmt.Errorf("malformed expression near %q", input)
	}
	tbl := cleanTableName(input)
	if tbl == "" {
		return nil, fmt.Errorf("empty relation name")
	}
	return &RAExpression{Type: Relation, Table: tbl}, nil
}

func isUnaryOp(r rune) bool {
	switch r {
	case 'γ', 'σ', 'π', 'δ', 'τ', 'λ', 'ρ':
		return true
	default:
		return false
	}
}

// cleanHeader preserves valid SQL tokens including string literals ('...'), numbers,
// comparison/math operators, wildcards, dots, underscores, commas, and spaces.
func cleanHeader(s string) string {
	s = strings.TrimSpace(s)
	var b strings.Builder
	inSingle := false
	inDouble := false
	for _, r := range s {
		if r == '\'' && !inDouble {
			inSingle = !inSingle
			b.WriteRune(r)
			continue
		}
		if r == '"' && !inSingle {
			inDouble = !inDouble
			b.WriteRune(r)
			continue
		}
		if inSingle || inDouble {
			b.WriteRune(r)
			continue
		}
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') ||
			strings.ContainsRune(" ><=!*._(),+-/%:", r) {
			b.WriteRune(r)
		}
	}
	return strings.TrimSpace(b.String())
}

func cleanTableName(s string) string {
	s = strings.Trim(s, "() \t\n\r")
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') ||
			strings.ContainsRune("_.\"` ", r) {
			b.WriteRune(r)
		}
	}
	return strings.TrimSpace(b.String())
}

func stripOuterParens(s string) string {
	for strings.HasPrefix(s, "(") && strings.HasSuffix(s, ")") {
		if findMatchingParen(s, 0) == len(s)-1 {
			s = strings.TrimSpace(s[1 : len(s)-1])
		} else {
			break
		}
	}
	return s
}

func validateBalancedParens(s string) error {
	depth := 0
	inSingle := false
	inDouble := false
	for i := 0; i < len(s); {
		r, w := utf8.DecodeRuneInString(s[i:])
		if r == '\'' && !inDouble {
			inSingle = !inSingle
		} else if r == '"' && !inSingle {
			inDouble = !inDouble
		} else if !inSingle && !inDouble {
			if r == '(' {
				depth++
			} else if r == ')' {
				depth--
				if depth < 0 {
					return fmt.Errorf("unexpected ')' at position %d", i)
				}
			}
		}
		i += w
	}
	if inSingle || inDouble {
		return fmt.Errorf("unclosed string literal")
	}
	if depth != 0 {
		return fmt.Errorf("unclosed '(' (%d unclosed)", depth)
	}
	return nil
}

// findStructuralParen finds the opening '(' whose matching ')' is the final ')' of the expression.
func findStructuralParen(s string, fromIdx int) int {
	lastClose := strings.LastIndex(s, ")")
	if lastClose == -1 {
		return -1
	}
	inSingle := false
	inDouble := false
	for i := fromIdx; i < len(s); {
		r, w := utf8.DecodeRuneInString(s[i:])
		if r == '\'' && !inDouble {
			inSingle = !inSingle
		} else if r == '"' && !inSingle {
			inDouble = !inDouble
		} else if !inSingle && !inDouble && r == '(' {
			if match := findMatchingParen(s, i); match == lastClose {
				return i
			}
		}
		i += w
	}
	return -1
}

// findMatchingParen finds the matching ')' for '(' at openIdx, respecting quotes.
func findMatchingParen(s string, openIdx int) int {
	depth := 0
	inSingle := false
	inDouble := false
	for i := openIdx; i < len(s); {
		r, w := utf8.DecodeRuneInString(s[i:])
		if r == '\'' && !inDouble {
			inSingle = !inSingle
		} else if r == '"' && !inSingle {
			inDouble = !inDouble
		} else if !inSingle && !inDouble {
			if r == '(' {
				depth++
			} else if r == ')' {
				depth--
				if depth == 0 {
					return i
				}
			}
		}
		i += w
	}
	return -1
}

func splitTopLevelSetOp(s string) (left, kind, right string, ok bool) {
	depth := 0
	inSingle := false
	inDouble := false
	for i := 0; i < len(s); {
		r, w := utf8.DecodeRuneInString(s[i:])
		if r == '\'' && !inDouble {
			inSingle = !inSingle
		} else if r == '"' && !inSingle {
			inDouble = !inDouble
		} else if !inSingle && !inDouble {
			if r == '(' {
				depth++
			} else if r == ')' {
				depth--
			} else if depth == 0 {
				switch r {
				case '∪':
					return s[:i], "UNION", s[i+w:], true
				case '∩':
					return s[:i], "INTERSECT", s[i+w:], true
				case '−':
					return s[:i], "EXCEPT", s[i+w:], true
				}
			}
		}
		i += w
	}
	return "", "", "", false
}

// splitTopLevelJoin splits the rightmost top-level ⨝ so multi-way joins associate left-to-right.
func splitTopLevelJoin(s string) (left, cond, right string, ok bool) {
	depth := 0
	braceDepth := 0
	inSingle := false
	inDouble := false
	lastJoinIdx := -1
	joinLen := len("⨝")

	for i := 0; i < len(s); {
		r, w := utf8.DecodeRuneInString(s[i:])
		if r == '\'' && !inDouble {
			inSingle = !inSingle
		} else if r == '"' && !inSingle {
			inDouble = !inDouble
		} else if !inSingle && !inDouble {
			switch r {
			case '(':
				depth++
			case ')':
				depth--
			case '{':
				braceDepth++
			case '}':
				if braceDepth > 0 {
					braceDepth--
				}
			case '⨝':
				if depth == 0 && braceDepth == 0 {
					lastJoinIdx = i
				}
			}
		}
		i += w
	}

	if lastJoinIdx == -1 {
		return "", "", "", false
	}

	leftPart := strings.TrimSpace(s[:lastJoinIdx])
	rest := strings.TrimSpace(s[lastJoinIdx+joinLen:])
	condition := ""
	rightPart := rest

	if strings.HasPrefix(rest, "_") || strings.HasPrefix(rest, "{") {
		condStart := strings.Index(rest, "{")
		condEnd := findMatchingBrace(rest, condStart)
		if condStart != -1 && condEnd != -1 {
			condition = strings.TrimSpace(rest[condStart+1 : condEnd])
			rightPart = strings.TrimSpace(rest[condEnd+1:])
		} else {
			parts := strings.SplitN(rest, " ", 2)
			if len(parts) == 2 {
				condition = strings.Trim(parts[0], "_{}")
				rightPart = strings.TrimSpace(parts[1])
			}
		}
	}

	return leftPart, condition, rightPart, true
}

func findMatchingBrace(s string, openIdx int) int {
	if openIdx < 0 || openIdx >= len(s) || s[openIdx] != '{' {
		return -1
	}
	depth := 0
	for i := openIdx; i < len(s); i++ {
		if s[i] == '{' {
			depth++
		} else if s[i] == '}' {
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func splitHaving(header string) (cols, having string) {
	upper := strings.ToUpper(header)
	// Look for top-level " HAVING " outside quotes/parens.
	depth := 0
	inSingle := false
	inDouble := false
	for i := 0; i < len(header); i++ {
		c := header[i]
		if c == '\'' && !inDouble {
			inSingle = !inSingle
		} else if c == '"' && !inSingle {
			inDouble = !inDouble
		} else if !inSingle && !inDouble {
			if c == '(' {
				depth++
			} else if c == ')' && depth > 0 {
				depth--
			} else if depth == 0 && strings.HasPrefix(upper[i:], " HAVING ") {
				return strings.TrimSpace(header[:i]), strings.TrimSpace(header[i+len(" HAVING "):])
			}
		}
	}
	return header, ""
}

func formatTableSource(s string) string {
	s = strings.Trim(s, "() ")
	s = strings.ReplaceAll(s, "⨝", " NATURAL JOIN ")
	return strings.TrimSpace(s)
}

// splitColumns splits a comma-separated list respecting parentheses and string quotes.
func splitColumns(s string) []string {
	s = strings.TrimSpace(s)
	if s == "" || s == "*" {
		return []string{"*"}
	}

	var parts []string
	depth := 0
	inSingle := false
	inDouble := false
	start := 0
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == '\'' && !inDouble {
			inSingle = !inSingle
		} else if c == '"' && !inSingle {
			inDouble = !inDouble
		} else if !inSingle && !inDouble {
			switch c {
			case '(':
				depth++
			case ')':
				if depth > 0 {
					depth--
				}
			case ',':
				if depth == 0 {
					parts = append(parts, strings.TrimSpace(s[start:i]))
					start = i + 1
				}
			}
		}
	}
	parts = append(parts, strings.TrimSpace(s[start:]))
	return parts
}
