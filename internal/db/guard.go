package db

import (
	"fmt"
	"regexp"
	"strings"
)

var validIdentRe = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

var forbiddenKeywords = []string{
	"INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE",
	"CREATE", "REPLACE", "ATTACH", "DETACH", "PRAGMA", "COPY",
	"GRANT", "REVOKE", "VACUUM", "REINDEX", "CALL", "EXEC",
	"EXECUTE", "MERGE", "LOAD_FILE", "OUTFILE", "DUMPFILE",
}

// ValidateReadOnlySQL verifies that a SQL string is a single, read-only SELECT/WITH query.
func ValidateReadOnlySQL(query string) error {
	sanitized := stripCommentsAndStrings(query)
	trimmed := strings.TrimSpace(sanitized)
	if trimmed == "" {
		return fmt.Errorf("empty SQL query")
	}

	// Allow a single optional trailing semicolon, but reject stacked statements.
	trimmed = strings.TrimSpace(strings.TrimSuffix(trimmed, ";"))
	if trimmed == "" {
		return fmt.Errorf("empty SQL query")
	}
	if strings.Contains(trimmed, ";") {
		return fmt.Errorf("multiple SQL statements are not allowed")
	}

	upper := strings.ToUpper(trimmed)
	if !strings.HasPrefix(upper, "SELECT") && !strings.HasPrefix(upper, "WITH") {
		return fmt.Errorf("only SELECT or WITH read-only queries are permitted")
	}

	// Tokenize words to prevent false matches inside column names like "created_at" or "updated_by".
	words := tokenizeUpperWords(upper)
	wordSet := make(map[string]bool, len(words))
	for _, w := range words {
		wordSet[w] = true
	}
	for _, kw := range forbiddenKeywords {
		if wordSet[kw] {
			return fmt.Errorf("forbidden SQL keyword %q in read-only mode", kw)
		}
	}
	return nil
}

// QuoteIdentifier validates and safely quotes a SQL identifier for the given dialect.
func QuoteIdentifier(dialect, ident string) (string, error) {
	ident = strings.TrimSpace(ident)
	if !validIdentRe.MatchString(ident) {
		return "", fmt.Errorf("invalid SQL identifier %q", ident)
	}
	if strings.EqualFold(dialect, "mysql") {
		return "`" + ident + "`", nil
	}
	return `"` + ident + `"`, nil
}

func stripCommentsAndStrings(sql string) string {
	var b strings.Builder
	n := len(sql)
	inSingle := false
	inDouble := false
	inLineComment := false
	inBlockComment := false

	for i := 0; i < n; i++ {
		c := sql[i]
		if inLineComment {
			if c == '\n' {
				inLineComment = false
				b.WriteByte(' ')
			}
			continue
		}
		if inBlockComment {
			if c == '*' && i+1 < n && sql[i+1] == '/' {
				inBlockComment = false
				i++
				b.WriteByte(' ')
			}
			continue
		}
		if inSingle {
			if c == '\'' {
				if i+1 < n && sql[i+1] == '\'' {
					i++
					continue
				}
				inSingle = false
				b.WriteByte(' ')
			}
			continue
		}
		if inDouble {
			if c == '"' {
				if i+1 < n && sql[i+1] == '"' {
					i++
					continue
				}
				inDouble = false
				b.WriteByte(' ')
			}
			continue
		}

		if c == '-' && i+1 < n && sql[i+1] == '-' {
			inLineComment = true
			i++
			continue
		}
		if c == '/' && i+1 < n && sql[i+1] == '*' {
			inBlockComment = true
			i++
			continue
		}
		if c == '\'' {
			inSingle = true
			b.WriteByte(' ')
			continue
		}
		if c == '"' {
			inDouble = true
			b.WriteByte(' ')
			continue
		}
		b.WriteByte(c)
	}
	return b.String()
}

func tokenizeUpperWords(s string) []string {
	var words []string
	var cur strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' {
			cur.WriteByte(c)
		} else if cur.Len() > 0 {
			words = append(words, cur.String())
			cur.Reset()
		}
	}
	if cur.Len() > 0 {
		words = append(words, cur.String())
	}
	return words
}
