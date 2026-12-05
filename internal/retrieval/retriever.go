package retrieval

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode"

	"ra-sql-agent/internal/db"
)

// EmbeddingConfig configures optional vector similarity ranking via an OpenAI-compatible /embeddings endpoint.
type EmbeddingConfig struct {
	BaseURL string
	APIKey  string
	Model   string
}

// Retriever ranks relevant database tables for a natural-language question using
// BM25-style lexical matching, optional semantic embeddings, and 1-hop FK expansion.
type Retriever struct {
	embCfg EmbeddingConfig
	client *http.Client

	mu       sync.RWMutex
	embCache map[string][]float64
}

// NewRetriever creates a hybrid schema retriever.
func NewRetriever(embCfg EmbeddingConfig) *Retriever {
	return &Retriever{
		embCfg:   embCfg,
		client:   &http.Client{Timeout: 10 * time.Second},
		embCache: make(map[string][]float64),
	}
}

// RetrieveTables selects up to topK most relevant tables (plus 1-hop FK-connected tables)
// from schema for the given natural-language question.
func (r *Retriever) RetrieveTables(ctx context.Context, question string, schema *db.DatabaseSchema, topK int) []db.TableInfo {
	if schema == nil || len(schema.Tables) == 0 {
		return nil
	}
	if topK <= 0 || len(schema.Tables) <= topK {
		out := make([]db.TableInfo, len(schema.Tables))
		copy(out, schema.Tables)
		return out
	}

	qTokens := tokenize(question)
	docs := make([][]string, len(schema.Tables))
	docTexts := make([]string, len(schema.Tables))
	avgLen := 0.0
	df := make(map[string]int)

	for i, tbl := range schema.Tables {
		text := tableDocumentText(tbl)
		docTexts[i] = text
		tokens := tokenize(text)
		docs[i] = tokens
		avgLen += float64(len(tokens))

		seen := make(map[string]bool)
		for _, tok := range tokens {
			if !seen[tok] {
				df[tok]++
				seen[tok] = true
			}
		}
	}
	avgLen /= float64(len(schema.Tables))
	if avgLen == 0 {
		avgLen = 1
	}

	scores := make([]float64, len(schema.Tables))
	nDocs := float64(len(schema.Tables))
	const k1 = 1.5
	const b = 0.75

	for i, doc := range docs {
		tf := make(map[string]int)
		for _, tok := range doc {
			tf[tok]++
		}
		dl := float64(len(doc))
		score := 0.0
		for _, qt := range qTokens {
			freq := float64(tf[qt])
			if freq == 0 {
				// Partial prefix/substring boost for schema tokens like "dept" vs "departments"
				for dt := range tf {
					if len(qt) >= 3 && len(dt) >= 3 && (strings.Contains(dt, qt) || strings.Contains(qt, dt)) {
						score += 0.35
					}
				}
				continue
			}
			n := float64(df[qt])
			idf := math.Log(1.0 + (nDocs-n+0.5)/(n+0.5))
			denom := freq + k1*(1.0-b+b*(dl/avgLen))
			score += idf * (freq * (k1 + 1.0)) / denom
		}
		// Boost direct table name mentions in question
		tblLower := strings.ToLower(schema.Tables[i].Name)
		qLower := strings.ToLower(question)
		if strings.Contains(qLower, tblLower) || strings.Contains(qLower, strings.TrimSuffix(tblLower, "s")) {
			score += 2.5
		}
		scores[i] = score
	}

	// Blend optional semantic embeddings if configured.
	if r != nil && r.embCfg.APIKey != "" && r.embCfg.BaseURL != "" && r.embCfg.Model != "" {
		if semScores, err := r.semanticScores(ctx, question, docTexts); err == nil && len(semScores) == len(scores) {
			for i := range scores {
				scores[i] += semScores[i] * 3.0
			}
		}
	}

	type ranked struct {
		idx   int
		score float64
	}
	rankedList := make([]ranked, len(schema.Tables))
	for i := range schema.Tables {
		rankedList[i] = ranked{idx: i, score: scores[i]}
	}
	sort.Slice(rankedList, func(i, j int) bool {
		if rankedList[i].score == rankedList[j].score {
			return schema.Tables[rankedList[i].idx].Name < schema.Tables[rankedList[j].idx].Name
		}
		return rankedList[i].score > rankedList[j].score
	})

	selected := make(map[string]bool)
	var result []db.TableInfo
	for i := 0; i < topK && i < len(rankedList); i++ {
		tbl := schema.Tables[rankedList[i].idx]
		selected[strings.ToLower(tbl.Name)] = true
		result = append(result, tbl)
	}

	// 1-hop FK graph expansion (outgoing & incoming FKs) so joins have target tables.
	for _, tbl := range result {
		for _, fk := range tbl.ForeignKeys {
			key := strings.ToLower(fk.ToTable)
			if !selected[key] {
				if target := schema.FindTable(fk.ToTable); target != nil {
					selected[key] = true
					result = append(result, *target)
				}
			}
		}
	}
	for _, candidate := range schema.Tables {
		key := strings.ToLower(candidate.Name)
		if selected[key] {
			continue
		}
		for _, fk := range candidate.ForeignKeys {
			if selected[strings.ToLower(fk.ToTable)] {
				selected[key] = true
				result = append(result, candidate)
				break
			}
		}
	}

	return result
}

func tableDocumentText(t db.TableInfo) string {
	var parts []string
	parts = append(parts, t.Name)
	for _, c := range t.Columns {
		parts = append(parts, c.Name, c.Type)
	}
	for _, fk := range t.ForeignKeys {
		parts = append(parts, fk.FromColumn, fk.ToTable, fk.ToColumn)
	}
	return strings.Join(parts, " ")
}

func tokenize(s string) []string {
	var tokens []string
	var cur strings.Builder

	flush := func() {
		if cur.Len() > 0 {
			w := strings.ToLower(cur.String())
			tokens = append(tokens, w)
			if len(w) > 3 && strings.HasSuffix(w, "s") && !strings.HasSuffix(w, "ss") {
				tokens = append(tokens, strings.TrimSuffix(w, "s"))
			}
			cur.Reset()
		}
	}

	var prev rune
	for _, r := range s {
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			flush()
			prev = 0
			continue
		}
		if prev != 0 && unicode.IsLower(prev) && unicode.IsUpper(r) {
			flush()
		}
		cur.WriteRune(r)
		prev = r
	}
	flush()
	return tokens
}

func (r *Retriever) semanticScores(ctx context.Context, question string, docTexts []string) ([]float64, error) {
	qVec, err := r.embedText(ctx, question)
	if err != nil {
		return nil, err
	}
	scores := make([]float64, len(docTexts))
	for i, doc := range docTexts {
		dVec, err := r.embedTextCached(ctx, doc)
		if err != nil {
			return nil, err
		}
		scores[i] = cosineSimilarity(qVec, dVec)
	}
	return scores, nil
}

func (r *Retriever) embedTextCached(ctx context.Context, text string) ([]float64, error) {
	r.mu.RLock()
	vec, ok := r.embCache[text]
	r.mu.RUnlock()
	if ok {
		return vec, nil
	}
	vec, err := r.embedText(ctx, text)
	if err != nil {
		return nil, err
	}
	r.mu.Lock()
	r.embCache[text] = vec
	r.mu.Unlock()
	return vec, nil
}

func (r *Retriever) embedText(ctx context.Context, text string) ([]float64, error) {
	payload, _ := json.Marshal(map[string]interface{}{
		"model": r.embCfg.Model,
		"input": text,
	})
	url := strings.TrimRight(r.embCfg.BaseURL, "/") + "/embeddings"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+r.embCfg.APIKey)

	resp, err := r.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, &httpStatusError{code: resp.StatusCode}
	}

	var parsed struct {
		Data []struct {
			Embedding []float64 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil || len(parsed.Data) == 0 {
		return nil, &httpStatusError{code: resp.StatusCode}
	}
	return parsed.Data[0].Embedding, nil
}

type httpStatusError struct{ code int }

func (e *httpStatusError) Error() string { return "embedding API error" }

func cosineSimilarity(a, b []float64) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}
