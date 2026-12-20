package agent

import (
	"context"
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"ra-sql-agent/internal/config"
	"ra-sql-agent/internal/db"

	_ "github.com/glebarez/go-sqlite"
)

func openTestStore(t *testing.T) *db.Store {
	t.Helper()
	conn, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })
	cfg := config.DefaultConfig()
	cfg.Driver = "sqlite"
	cfg.Dialect = "sqlite"
	store := db.NewStoreWithDB(conn, cfg)
	if err := store.Seed(context.Background()); err != nil {
		t.Fatal(err)
	}
	return store
}

func TestAgentToolCallingSelfCorrectionLoop(t *testing.T) {
	store := openTestStore(t)
	var callNum atomic.Int32

	mockLLM := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-openai-key" {
			t.Errorf("missing bearer auth header: %q", r.Header.Get("Authorization"))
		}
		step := callNum.Add(1)
		switch step {
		case 1:
			// Step 1: Intentionally propose a bad column name so validate_ra catches it.
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"choices": []map[string]interface{}{
					{
						"finish_reason": "tool_calls",
						"message": map[string]interface{}{
							"role": "assistant",
							"tool_calls": []map[string]interface{}{
								{
									"id":   "call_1",
									"type": "function",
									"function": map[string]interface{}{
										"name":      "validate_ra",
										"arguments": `{"ra":"π wrong_col (employees)"}`,
									},
								},
							},
						},
					},
				},
			})
		case 2:
			// Step 2: Self-correct using valid column name.
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"choices": []map[string]interface{}{
					{
						"finish_reason": "tool_calls",
						"message": map[string]interface{}{
							"role": "assistant",
							"tool_calls": []map[string]interface{}{
								{
									"id":   "call_2",
									"type": "function",
									"function": map[string]interface{}{
										"name":      "validate_ra",
										"arguments": `{"ra":"π name, salary (σ salary > 75000 (employees))"}`,
									},
								},
							},
						},
					},
				},
			})
		default:
			// Step 3: Return final JSON answer.
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"choices": []map[string]interface{}{
					{
						"finish_reason": "stop",
						"message": map[string]interface{}{
							"role":    "assistant",
							"content": `{"ra":"π name, salary (σ salary > 75000 (employees))","explanation":"Selects employees earning more than 75000."}`,
						},
					},
				},
			})
		}
	}))
	defer mockLLM.Close()

	cfg := config.DefaultConfig()
	cfg.LLMProvider = "openai"
	cfg.LLMBaseURL = mockLLM.URL
	cfg.LLMAPIKey = "test-openai-key"
	cfg.LLMModel = "gpt-4o-mini"
	cfg.AgentEnableTools = true
	cfg.AgentMaxSteps = 5

	ag := NewAgent(cfg, nil, store, nil)
	res, err := ag.GenerateQuery(context.Background(), GenerateRequest{
		Question: "Show employees making over 75000",
	})
	if err != nil {
		t.Fatalf("GenerateQuery failed: %v", err)
	}
	if len(res.ToolTrace) != 2 {
		t.Fatalf("expected 2 tool calls in trace, got %d", len(res.ToolTrace))
	}
	if res.ToolTrace[0].OK || !res.ToolTrace[1].OK {
		t.Fatalf("expected first tool call to fail and second to succeed: %+v", res.ToolTrace)
	}
	if res.SQL != "SELECT name, salary FROM (SELECT * FROM employees WHERE salary > 75000) AS sub" {
		t.Fatalf("unexpected compiled SQL: %s", res.SQL)
	}
}

func TestGeminiAndAnthropicProvidersAndRetries(t *testing.T) {
	// Gemini mock with transient 429 retry
	var gemAttempts atomic.Int32
	gemSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-goog-api-key") != "gem-key" {
			t.Errorf("missing gemini key header")
		}
		if gemAttempts.Add(1) == 1 {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":"rate limit"}`))
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"candidates": []map[string]interface{}{
				{
					"finishReason": "STOP",
					"content": map[string]interface{}{
						"parts": []map[string]interface{}{
							{"text": `{"ra":"π name (departments)","explanation":"Lists department names."}`},
						},
					},
				},
			},
		})
	}))
	defer gemSrv.Close()

	gemCfg := config.DefaultConfig()
	gemCfg.LLMProvider = "gemini"
	gemCfg.LLMBaseURL = gemSrv.URL
	gemCfg.LLMAPIKey = "gem-key"
	gemCfg.LLMModel = "gemini-2.5-flash"
	gemCfg.AgentEnableTools = false

	agGem := NewAgent(gemCfg, nil, nil, nil)
	res, err := agGem.GenerateQuery(context.Background(), GenerateRequest{
		Question: "List departments",
		Schema:   "Table departments: (id, name)",
	})
	if err != nil {
		t.Fatalf("Gemini GenerateQuery failed: %v", err)
	}
	if res.Provider != "gemini" || res.SQL != "SELECT name FROM departments" {
		t.Fatalf("unexpected Gemini result: %+v", res)
	}

	// Anthropic mock with tool_use
	antSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-api-key") != "ant-key" || r.Header.Get("anthropic-version") == "" {
			t.Errorf("missing anthropic headers")
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"stop_reason": "end_turn",
			"content": []map[string]interface{}{
				{"type": "text", "text": `{"ra":"γ count(*) (employees)","explanation":"Counts employees."}`},
			},
		})
	}))
	defer antSrv.Close()

	antCfg := config.DefaultConfig()
	antCfg.LLMProvider = "anthropic"
	antCfg.LLMBaseURL = antSrv.URL
	antCfg.LLMAPIKey = "ant-key"
	antCfg.LLMModel = "claude-sonnet-4-20250514"
	antCfg.AgentEnableTools = false

	agAnt := NewAgent(antCfg, nil, nil, nil)
	resAnt, err := agAnt.GenerateQuery(context.Background(), GenerateRequest{
		Question: "How many employees?",
		Schema:   "Table employees: (id, name)",
	})
	if err != nil {
		t.Fatalf("Anthropic GenerateQuery failed: %v", err)
	}
	if resAnt.Provider != "anthropic" || resAnt.SQL != "SELECT count(*) FROM employees" {
		t.Fatalf("unexpected Anthropic result: %+v", resAnt)
	}
}

func TestLegacyLocalFallbackToCompletions(t *testing.T) {
	localSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/chat/completions" {
			http.NotFound(w, r)
			return
		}
		if r.URL.Path == "/completions" {
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"choices": []map[string]interface{}{
					{"text": "π name (employees)"},
				},
			})
			return
		}
		t.Fatalf("unexpected path: %s", r.URL.Path)
	}))
	defer localSrv.Close()

	cfg := config.DefaultConfig()
	cfg.LLMProvider = "local"
	cfg.LLMBaseURL = localSrv.URL
	cfg.AgentEnableTools = false

	ag := NewAgent(cfg, nil, nil, nil)
	res, err := ag.GenerateQuery(context.Background(), GenerateRequest{
		Question: "List employee names",
		Schema:   "Table employees: (id, name)",
	})
	if err != nil {
		t.Fatalf("legacy local fallback failed: %v", err)
	}
	if res.SQL != "SELECT name FROM employees" {
		t.Fatalf("unexpected legacy local SQL: %s", res.SQL)
	}
}

func TestLocalLangGraphAgentDelegation(t *testing.T) {
	store := openTestStore(t)
	graphSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/agent/query" {
			t.Fatalf("expected /agent/query, got %s", r.URL.Path)
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"ra":              "π name, salary (σ salary > 75000 (employees))",
			"sql":             "SELECT name, salary FROM (SELECT * FROM employees WHERE salary > 75000) AS sub",
			"complexity":      "complex",
			"valid":           true,
			"attempts":        2,
			"relevant_tables": []string{"employees"},
			"model":           "unsloth/Llama-3.2-1B",
			"trace": []map[string]interface{}{
				{"step": "analyze_and_route", "complexity": "complex"},
				{"step": "validate_schema_and_sqlite", "ok": true},
			},
		})
	}))
	defer graphSrv.Close()

	cfg := config.DefaultConfig()
	cfg.LLMProvider = "local"
	cfg.LLMBaseURL = graphSrv.URL
	cfg.AgentEnableTools = true

	ag := NewAgent(cfg, nil, store, nil)
	res, err := ag.GenerateQuery(context.Background(), GenerateRequest{
		Question: "Show employees making over 75000",
	})
	if err != nil {
		t.Fatalf("local LangGraph delegation failed: %v", err)
	}
	if res.Model != "unsloth/Llama-3.2-1B" {
		t.Fatalf("expected Llama-3.2-1B model, got %s", res.Model)
	}
	if len(res.ToolTrace) != 2 {
		t.Fatalf("expected 2 LangGraph trace entries, got %d", len(res.ToolTrace))
	}
	if res.SQL != "SELECT name, salary FROM (SELECT * FROM employees WHERE salary > 75000) AS sub" {
		t.Fatalf("unexpected SQL: %s", res.SQL)
	}
}

func TestGeminiToolLoopPreservesThoughtSignature(t *testing.T) {
	store := openTestStore(t)
	var step atomic.Int32
	var echoedSignature string

	gemSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := step.Add(1)
		if n == 1 {
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"candidates": []map[string]interface{}{
					{
						"finishReason": "STOP",
						"content": map[string]interface{}{
							"parts": []map[string]interface{}{
								{"thought": true, "text": "Checking RA against schema"},
								{
									"functionCall": map[string]interface{}{
										"name": "validate_ra",
										"args": map[string]interface{}{"ra": "π name (employees)"},
									},
									"thoughtSignature": "sig-opaque-xyz",
								},
							},
						},
					},
				},
			})
			return
		}

		var payload struct {
			Contents []struct {
				Role  string `json:"role"`
				Parts []struct {
					ThoughtSignature string                 `json:"thoughtSignature"`
					FunctionCall     map[string]interface{} `json:"functionCall"`
				} `json:"parts"`
			} `json:"contents"`
		}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Fatalf("failed to decode gemini request: %v", err)
		}
		for _, c := range payload.Contents {
			if c.Role == "model" {
				for _, p := range c.Parts {
					if p.FunctionCall != nil {
						echoedSignature = p.ThoughtSignature
					}
				}
			}
		}

		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"candidates": []map[string]interface{}{
				{
					"finishReason": "STOP",
					"content": map[string]interface{}{
						"parts": []map[string]interface{}{
							{"text": `{"ra":"π name (employees)","explanation":"Lists employee names."}`},
						},
					},
				},
			},
		})
	}))
	defer gemSrv.Close()

	cfg := config.DefaultConfig()
	cfg.LLMProvider = "gemini"
	cfg.LLMBaseURL = gemSrv.URL
	cfg.LLMAPIKey = "gem-key"
	cfg.LLMModel = "gemini-3.5-flash-lite"
	cfg.AgentEnableTools = true
	cfg.AgentMaxSteps = 4

	ag := NewAgent(cfg, nil, store, nil)
	res, err := ag.GenerateQuery(context.Background(), GenerateRequest{
		Question: "List employee names",
	})
	if err != nil {
		t.Fatalf("Gemini tool loop failed: %v", err)
	}
	if echoedSignature != "sig-opaque-xyz" {
		t.Fatalf("expected thoughtSignature to round-trip, got %q", echoedSignature)
	}
	if res.SQL != "SELECT name FROM employees" {
		t.Fatalf("unexpected compiled SQL: %s", res.SQL)
	}
}

func TestAgentCustomSchemaOverrideUsesProvidedTablesAndSkipsStoreExplain(t *testing.T) {
	// Store has only seeded employees/departments, while request supplies a Spider schema "concert".
	store := openTestStore(t)
	var step atomic.Int32

	mockLLM := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := step.Add(1)
		if n == 1 {
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"choices": []map[string]interface{}{
					{
						"finish_reason": "tool_calls",
						"message": map[string]interface{}{
							"role": "assistant",
							"tool_calls": []map[string]interface{}{
								{
									"id":   "call_1",
									"type": "function",
									"function": map[string]interface{}{
										"name":      "validate_ra",
										"arguments": `{"ra":"π concert_name (concert)"}`,
									},
								},
							},
						},
					},
				},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"choices": []map[string]interface{}{
				{
					"finish_reason": "stop",
					"message": map[string]interface{}{
						"role":    "assistant",
						"content": `{"ra":"π concert_name (concert)","explanation":"Projects concert names."}`,
					},
				},
			},
		})
	}))
	defer mockLLM.Close()

	cfg := config.DefaultConfig()
	cfg.LLMProvider = "openai"
	cfg.LLMBaseURL = mockLLM.URL
	cfg.LLMAPIKey = "test-key"
	cfg.AgentEnableTools = true

	ag := NewAgent(cfg, nil, store, nil)
	res, err := ag.GenerateQuery(context.Background(), GenerateRequest{
		Question: "List all concert names",
		DBID:     "concert_singer",
		Schema:   "Table concert: (concert_id, concert_name)\nTable singer: (singer_id, name)",
	})
	if err != nil {
		t.Fatalf("GenerateQuery with schema override failed: %v", err)
	}
	if len(res.ToolTrace) != 1 || !res.ToolTrace[0].OK {
		t.Fatalf("expected validate_ra to succeed without failing on forge.db EXPLAIN: %+v", res.ToolTrace)
	}
	if res.SQL != "SELECT concert_name FROM concert" {
		t.Fatalf("unexpected compiled SQL: %s", res.SQL)
	}
}
