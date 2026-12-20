package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"strings"
	"time"

	"ra-sql-agent/internal/algebra"
	"ra-sql-agent/internal/config"
	"ra-sql-agent/internal/db"
	"ra-sql-agent/internal/retrieval"
)

// GenerateRequest describes a natural-language query translation request.
type GenerateRequest struct {
	Question string
	DBID     string
	Mode     string // "standard", "frozen", or provider override
	Schema   string // Optional fallback schema string when no DB store is attached
}

// GenerateResult contains the generated RA, compiled SQL, retrieval info, and tool trace.
type GenerateResult struct {
	RA              string           `json:"ra"`
	SQL             string           `json:"sql"`
	Explanation     string           `json:"explanation,omitempty"`
	RetrievedTables []string         `json:"retrieved_tables,omitempty"`
	ToolTrace       []ToolTraceEntry `json:"tool_trace,omitempty"`
	Provider        string           `json:"provider"`
	Model           string           `json:"model"`
	Warnings        []string         `json:"warnings,omitempty"`
}

// Agent orchestrates schema retrieval, LLM inference (online or local), tool calling, and RA compilation.
type Agent struct {
	cfg       *config.Config
	provider  Provider
	store     *db.Store
	retriever *retrieval.Retriever
}

// NewAgent builds an Agent wired to a Provider, DB Store (optional), and Schema Retriever.
func NewAgent(cfg *config.Config, provider Provider, store *db.Store, retriever *retrieval.Retriever) *Agent {
	if cfg == nil {
		cfg = config.DefaultConfig()
		config.ResolveDefaults(cfg)
	}
	if provider == nil {
		provider = NewProvider(cfg)
	}
	if retriever == nil {
		retriever = retrieval.NewRetriever(retrieval.EmbeddingConfig{
			BaseURL: cfg.EmbeddingBaseURL,
			APIKey:  cfg.EmbeddingAPIKey,
			Model:   cfg.EmbeddingModel,
		})
	}
	return &Agent{
		cfg:       cfg,
		provider:  provider,
		store:     store,
		retriever: retriever,
	}
}

// GenerateQuery translates a natural-language question into validated Relational Algebra and SQL.
func (a *Agent) GenerateQuery(ctx context.Context, req GenerateRequest) (*GenerateResult, error) {
	if strings.TrimSpace(req.Question) == "" {
		return nil, fmt.Errorf("question cannot be empty")
	}

	var fullSchema *db.DatabaseSchema
	var err error
	activeStore := a.store
	hasCustomSchema := strings.TrimSpace(req.Schema) != ""
	if hasCustomSchema {
		// Explicit schema override (e.g., Spider/eval) should not bind tool EXPLAIN to a different DB store.
		activeStore = nil
		fullSchema = parseSchemaPrompt(req.Schema, req.DBID)
	} else if a.store != nil {
		fullSchema, err = a.store.GetSchema(ctx)
		if err != nil {
			fullSchema = nil
		}
	}

	// Select top-K relevant tables (with 1-hop FK neighbors) when structured schema is available.
	var retrieved []db.TableInfo
	var retrievedNames []string
	schemaPrompt := req.Schema
	if fullSchema != nil && len(fullSchema.Tables) > 0 {
		retrieved = a.retriever.RetrieveTables(ctx, req.Question, fullSchema, a.cfg.SchemaTopK)
		for _, t := range retrieved {
			retrievedNames = append(retrievedNames, t.Name)
		}
		if a.provider.Name() == "local" && !a.cfg.AgentEnableTools {
			schemaPrompt = (&db.DatabaseSchema{Dialect: fullSchema.Dialect, Tables: retrieved}).FormatCompact()
		} else {
			schemaPrompt = db.FormatTablesRich(retrieved)
		}
	}

	// Local LangGraph + LangChain multi-step validation path (with legacy fallback).
	if a.provider.Name() == "local" && a.cfg.AgentEnableTools {
		if res, ok, err := a.runLocalLangGraph(ctx, req, activeStore, schemaPrompt, retrievedNames); ok {
			return res, err
		}
	}

	// Legacy single-shot path for fine-tuned local completion models without tool calling.
	if a.provider.Name() == "local" && !a.cfg.AgentEnableTools {
		ra, err := a.runLegacySingleShot(ctx, req, activeStore, schemaPrompt)
		if err != nil {
			return nil, err
		}
		parsed := algebra.ParseRA(ra)
		sqlStr := parsed.ToSQL()
		if activeStore != nil {
			sqlStr = db.NormalizeSQL(sqlStr, activeStore.Dialect())
		}
		return &GenerateResult{
			RA:              parsed.String(),
			SQL:             sqlStr,
			RetrievedTables: retrievedNames,
			Provider:        a.provider.Name(),
			Model:           a.provider.Model(),
		}, nil
	}

	return a.runToolLoop(ctx, req, activeStore, fullSchema, schemaPrompt, retrievedNames)
}

func parseSchemaPrompt(schemaText, dialect string) *db.DatabaseSchema {
	parsed := &db.DatabaseSchema{Dialect: dialect}
	for _, rawLine := range strings.Split(schemaText, "\n") {
		line := strings.TrimSpace(rawLine)
		if !strings.HasPrefix(line, "Table ") {
			continue
		}
		colonIdx := strings.Index(line, ":")
		if colonIdx <= len("Table ") {
			continue
		}
		tblName := strings.TrimSpace(line[len("Table "):colonIdx])
		colsPart := strings.TrimSpace(line[colonIdx+1:])
		if idx := strings.Index(colsPart, "("); idx >= 0 {
			colsPart = colsPart[idx+1:]
		}
		if idx := strings.LastIndex(colsPart, ")"); idx >= 0 {
			colsPart = colsPart[:idx]
		}
		var cols []db.ColumnInfo
		for _, colRaw := range strings.Split(colsPart, ",") {
			colName := strings.TrimSpace(colRaw)
			if colName == "" {
				continue
			}
			// Strip optional type/tag suffixes in rich formatting like "id INTEGER [PK]".
			fields := strings.Fields(colName)
			if len(fields) > 0 {
				cols = append(cols, db.ColumnInfo{Name: fields[0]})
			}
		}
		parsed.Tables = append(parsed.Tables, db.TableInfo{
			Name:    tblName,
			Columns: cols,
		})
	}
	return parsed
}

func (a *Agent) runLocalLangGraph(
	ctx context.Context,
	req GenerateRequest,
	activeStore *db.Store,
	schemaPrompt string,
	retrievedNames []string,
) (*GenerateResult, bool, error) {
	baseURL := strings.TrimRight(a.cfg.LLMBaseURL, "/")
	if baseURL == "" {
		baseURL = "http://localhost:8000/v1"
	}

	dbID := req.DBID
	dbPath := ""
	if activeStore != nil {
		if dbID == "" {
			dbID = activeStore.Dialect()
		}
		if a.cfg.Dialect == "sqlite" && a.cfg.DSN != "" && a.cfg.DSN != ":memory:" {
			dbPath = a.cfg.DSN
		}
	}

	payload, _ := json.Marshal(map[string]interface{}{
		"question":     req.Question,
		"db_id":        dbID,
		"schema":       schemaPrompt,
		"db_path":      dbPath,
		"mode":         req.Mode,
		"max_attempts": a.cfg.AgentMaxSteps,
	})

	timeout := time.Duration(a.cfg.LLMTimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = 45 * time.Second
	}
	client := &http.Client{Timeout: timeout}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/agent/query", bytes.NewReader(payload))
	if err != nil {
		return nil, true, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if a.cfg.LLMAPIKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+a.cfg.LLMAPIKey)
	}

	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, true, fmt.Errorf("local LangGraph server unreachable: %w", err)
	}
	defer resp.Body.Close()

	// Gracefully fall back if a legacy completion-only server doesn't expose /v1/agent/query.
	if resp.StatusCode == http.StatusNotFound {
		return nil, false, nil
	}
	if resp.StatusCode != http.StatusOK {
		return nil, true, fmt.Errorf("local LangGraph server returned HTTP %d", resp.StatusCode)
	}

	var graphResp struct {
		RA               string                   `json:"ra"`
		SQL              string                   `json:"sql"`
		Complexity       string                   `json:"complexity"`
		Valid            bool                     `json:"valid"`
		Attempts         int                      `json:"attempts"`
		RelevantTables   []string                 `json:"relevant_tables"`
		ValidationErrors []string                 `json:"validation_errors"`
		Trace            []map[string]interface{} `json:"trace"`
		Model            string                   `json:"model"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&graphResp); err != nil {
		return nil, true, fmt.Errorf("invalid LangGraph response: %w", err)
	}

	raStr := extractRAFromText(graphResp.RA)
	if raStr == "" {
		return nil, true, fmt.Errorf("LangGraph returned empty RA expression")
	}

	var warnings []string
	expr, parseErr := algebra.ParseRAStrict(raStr)
	if parseErr != nil {
		warnings = append(warnings, fmt.Sprintf("RA parse warning: %v", parseErr))
		expr = algebra.ParseRA(raStr)
	}
	warnings = append(warnings, graphResp.ValidationErrors...)

	sqlStr := expr.ToSQL()
	if activeStore != nil {
		sqlStr = db.NormalizeSQL(sqlStr, activeStore.Dialect())
	}

	var toolTrace []ToolTraceEntry
	for idx, entry := range graphResp.Trace {
		stepName, _ := entry["step"].(string)
		rawBytes, _ := json.Marshal(entry)
		ok := true
		if b, exists := entry["ok"].(bool); exists {
			ok = b
		}
		toolTrace = append(toolTrace, ToolTraceEntry{
			Step:   idx + 1,
			Tool:   "langgraph:" + stepName,
			Args:   fmt.Sprintf("complexity=%s attempt=%d", graphResp.Complexity, graphResp.Attempts),
			Result: string(rawBytes),
			OK:     ok,
		})
	}

	tables := retrievedNames
	if len(tables) == 0 {
		tables = graphResp.RelevantTables
	}
	modelName := a.provider.Model()
	if graphResp.Model != "" {
		modelName = graphResp.Model
	}

	return &GenerateResult{
		RA:              expr.String(),
		SQL:             sqlStr,
		Explanation:     fmt.Sprintf("LangGraph (%s route, %d attempt(s))", graphResp.Complexity, graphResp.Attempts),
		RetrievedTables: tables,
		ToolTrace:       toolTrace,
		Provider:        a.provider.Name(),
		Model:           modelName,
		Warnings:        warnings,
	}, true, nil
}

func (a *Agent) runLegacySingleShot(ctx context.Context, req GenerateRequest, activeStore *db.Store, schemaInfo string) (string, error) {
	instruction := "Convert the natural language question to Relational Algebra."
	if req.Mode == "frozen" {
		instruction = "[CORE_STABILIZED] Convert the question to high-precision Relational Algebra logic."
	}
	dbID := req.DBID
	if dbID == "" && activeStore != nil {
		dbID = activeStore.Dialect()
	}
	prompt := fmt.Sprintf(`### Instruction:
%s
IMPORTANT: ONLY use tables and columns listed in the Schema. Do not hallucinate.

### Input:
Question: %s
Database: %s
Schema: %s

### Response:
RA: `, instruction, req.Question, dbID, schemaInfo)

	resp, err := a.provider.Chat(ctx, ChatRequest{
		Model:       a.provider.Model(),
		Messages:    []Message{{Role: "user", Content: prompt}},
		MaxTokens:   128,
		Temperature: 0.1,
	})
	if err != nil {
		return "", err
	}
	return extractRAFromText(resp.Content), nil
}

func (a *Agent) runToolLoop(
	ctx context.Context,
	req GenerateRequest,
	activeStore *db.Store,
	fullSchema *db.DatabaseSchema,
	schemaPrompt string,
	retrievedNames []string,
) (*GenerateResult, error) {
	dialect := req.DBID
	if activeStore != nil {
		dialect = activeStore.Dialect()
	}
	if dialect == "" {
		dialect = "sql"
	}

	systemPrompt := buildAgentSystemPrompt(dialect, req.Mode)
	userPrompt := fmt.Sprintf(
		"Question: %s\n\nRelevant Retrieved Schema:\n%s\nUse tools if you need additional tables or sample column values, call validate_ra to verify your Relational Algebra compiles and passes EXPLAIN, and then return your final JSON response {\"ra\": \"...\", \"explanation\": \"...\"}.",
		req.Question,
		schemaPrompt,
	)

	messages := []Message{
		{Role: "system", Content: systemPrompt},
		{Role: "user", Content: userPrompt},
	}

	var tools []ToolDefinition
	if a.cfg.AgentEnableTools {
		tools = agentTools()
	}

	executor := &toolExecutor{
		store:  activeStore,
		schema: fullSchema,
	}

	maxSteps := a.cfg.AgentMaxSteps
	if maxSteps <= 0 {
		maxSteps = 5
	}

	var trace []ToolTraceEntry
	var lastValidatedRA string
	var lastValidatedSQL string
	var finalContent string

	for step := 1; step <= maxSteps; step++ {
		resp, err := a.provider.Chat(ctx, ChatRequest{
			Model:       a.provider.Model(),
			Messages:    messages,
			Tools:       tools,
			MaxTokens:   a.cfg.LLMMaxTokens,
			Temperature: a.cfg.LLMTemperature,
		})
		if err != nil {
			return nil, err
		}

		if len(resp.ToolCalls) == 0 {
			finalContent = resp.Content
			break
		}

		messages = append(messages, Message{
			Role:      "assistant",
			Content:   resp.Content,
			ToolCalls: resp.ToolCalls,
		})

		for _, tc := range resp.ToolCalls {
			toolOut, ok := executor.execute(ctx, tc.Name, tc.Arguments)
			trace = append(trace, ToolTraceEntry{
				Step:   step,
				Tool:   tc.Name,
				Args:   tc.Arguments,
				Result: toolOut,
				OK:     ok,
			})
			if tc.Name == "validate_ra" && ok {
				var v struct {
					NormalizedRA string `json:"normalized_ra"`
					SQL          string `json:"sql"`
				}
				if json.Unmarshal([]byte(toolOut), &v) == nil && v.NormalizedRA != "" {
					lastValidatedRA = v.NormalizedRA
					lastValidatedSQL = v.SQL
				}
			}
			messages = append(messages, Message{
				Role:       "tool",
				Name:       tc.Name,
				ToolCallID: tc.ID,
				Content:    toolOut,
			})
		}
	}

	raStr, explanation := parseStructuredAnswer(finalContent)
	if raStr == "" && lastValidatedRA != "" {
		raStr = lastValidatedRA
	}
	if raStr == "" {
		return nil, fmt.Errorf("agent failed to produce a relational algebra expression")
	}

	var warnings []string
	expr, parseErr := algebra.ParseRAStrict(raStr)
	if parseErr != nil {
		if lastValidatedRA != "" {
			warnings = append(warnings, fmt.Sprintf("fell back to last validated RA after final parse warning: %v", parseErr))
			expr = algebra.ParseRA(lastValidatedRA)
		} else {
			warnings = append(warnings, fmt.Sprintf("RA parse warning: %v", parseErr))
			expr = algebra.ParseRA(raStr)
		}
	}

	sqlStr := expr.ToSQL()
	if lastValidatedSQL != "" && expr.String() == lastValidatedRA {
		sqlStr = lastValidatedSQL
	} else if activeStore != nil {
		sqlStr = db.NormalizeSQL(sqlStr, activeStore.Dialect())
	}

	return &GenerateResult{
		RA:              expr.String(),
		SQL:             sqlStr,
		Explanation:     explanation,
		RetrievedTables: retrievedNames,
		ToolTrace:       trace,
		Provider:        a.provider.Name(),
		Model:           a.provider.Model(),
		Warnings:        warnings,
	}, nil
}

func buildAgentSystemPrompt(dialect, mode string) string {
	extra := ""
	if mode == "frozen" {
		extra = "\nPrecision Mode: Be strictly faithful to schema column names and foreign keys; never guess columns."
	}
	return fmt.Sprintf(`You are an expert Relational Algebra & SQL compiler assistant for %s.
Translate the user's natural-language question into an exact Relational Algebra (RA) expression using ONLY tables and columns from the schema.%s

Supported RA Grammar:
- Projection: π col1, col2 (expr)
- Selection: σ condition (expr)   [e.g., σ salary > 70000 AND name = 'Alice' (employees)]
- Aggregation: γ group_col, count(*) (expr)  or  γ dept_id, count(*) HAVING count(*) > 1 (employees)
- Join: (left ⨝_{left.col = right.col} right)  or  (left ⨝ right) for natural join
- Distinct: δ (π col (expr))
- Sort (ORDER BY): τ col DESC (expr)
- Limit: λ 10 (expr)
- Rename: ρ alias (expr)
- Set Operations: (expr1) ∪ (expr2), (expr1) ∩ (expr2), (expr1) − (expr2)

Workflow:
1. Inspect the Retrieved Schema. If you need other tables, call list_tables / get_table_schema. If a filter value format is ambiguous, call sample_column_values.
2. Call validate_ra with your candidate RA expression to verify syntax and SQL EXPLAIN against the live database. If it returns an error, fix the RA and re-validate.
3. Once validated, reply with JSON: {"ra": "<validated RA>", "explanation": "<1-sentence summary>"}.`, dialect, extra)
}

var raLineRe = regexp.MustCompile(`(?i)^RA:\s*`)

func parseStructuredAnswer(raw string) (ra string, explanation string) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", ""
	}
	if idx := strings.Index(trimmed, "```"); idx != -1 {
		cleaned := strings.TrimPrefix(trimmed, "```json")
		cleaned = strings.TrimPrefix(cleaned, "```")
		if end := strings.LastIndex(cleaned, "```"); end != -1 {
			trimmed = strings.TrimSpace(cleaned[:end])
		}
	}
	var obj struct {
		RA          string `json:"ra"`
		Explanation string `json:"explanation"`
	}
	if strings.HasPrefix(trimmed, "{") && json.Unmarshal([]byte(trimmed), &obj) == nil && obj.RA != "" {
		return strings.TrimSpace(obj.RA), strings.TrimSpace(obj.Explanation)
	}
	return extractRAFromText(raw), ""
}

func extractRAFromText(raw string) string {
	clean := strings.ReplaceAll(raw, "\r\n", "\n")
	clean = strings.TrimSpace(raLineRe.ReplaceAllString(strings.TrimSpace(clean), ""))
	lines := strings.Split(clean, "\n")
	for _, line := range lines {
		trimmed := strings.TrimSpace(raLineRe.ReplaceAllString(strings.TrimSpace(line), ""))
		if strings.ContainsAny(trimmed, "γσπ⨝δτλρ∪∩−") {
			return trimmed
		}
	}
	if len(lines) > 0 {
		return strings.TrimSpace(lines[0])
	}
	return clean
}

// PredictRA preserves the legacy single-function API used by CLI mode and existing callers.
func PredictRA(question, dbID, schemaInfo, mode string) (string, error) {
	cfg, err := config.Load("./config.json")
	if err != nil {
		cfg = config.DefaultConfig()
		config.ResolveDefaults(cfg)
	}
	cfg.AgentEnableTools = false
	ag := NewAgent(cfg, nil, nil, nil)
	res, err := ag.GenerateQuery(context.Background(), GenerateRequest{
		Question: question,
		DBID:     dbID,
		Mode:     mode,
		Schema:   schemaInfo,
	})
	if err != nil {
		return "", err
	}
	return res.RA, nil
}
