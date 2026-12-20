package server

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"ra-sql-agent/internal/agent"
	"ra-sql-agent/internal/config"
	"ra-sql-agent/internal/db"
	"ra-sql-agent/internal/feedback"

	_ "github.com/glebarez/go-sqlite"
)

func setupTestServer(t *testing.T, authToken string) (*Server, *httptest.Server) {
	t.Helper()
	conn, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })

	mockLLM := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"choices": []map[string]interface{}{
				{
					"finish_reason": "stop",
					"message": map[string]interface{}{
						"role":    "assistant",
						"content": `{"ra":"π name (employees)","explanation":"Lists employee names."}`,
					},
				},
			},
		})
	}))
	t.Cleanup(mockLLM.Close)

	cfg := config.DefaultConfig()
	cfg.Driver = "sqlite"
	cfg.Dialect = "sqlite"
	cfg.LLMProvider = "openai"
	cfg.LLMBaseURL = mockLLM.URL
	cfg.LLMAPIKey = "test-key"
	cfg.AgentEnableTools = false
	cfg.APIAuthToken = authToken
	cfg.FeedbackLogPath = filepath.Join(t.TempDir(), "feedback.jsonl")

	store := db.NewStoreWithDB(conn, cfg)
	if err := store.Seed(context.Background()); err != nil {
		t.Fatal(err)
	}

	logger := slog.New(slog.NewJSONHandler(io.Discard, nil))
	fb := feedback.NewStore(cfg.FeedbackLogPath)
	ag := agent.NewAgent(cfg, nil, store, nil)
	srv := New(cfg, store, ag, fb, logger)
	srv.staticDir = filepath.Join(t.TempDir(), "no-static")

	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return srv, ts
}

func TestServerEndpointsAndSecurity(t *testing.T) {
	_, ts := setupTestServer(t, "")

	// Health & readiness
	resp, err := http.Get(ts.URL + "/healthz")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /healthz, got %v (err=%v)", resp, err)
	}
	resp.Body.Close()

	resp, err = http.Get(ts.URL + "/readyz")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /readyz, got %v (err=%v)", resp, err)
	}
	resp.Body.Close()

	// Schema retrieval endpoint
	resp, err = http.Get(ts.URL + "/api/schema?q=employees")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /api/schema, got %v (err=%v)", resp, err)
	}
	var schemaResp SchemaResponse
	_ = json.NewDecoder(resp.Body).Decode(&schemaResp)
	resp.Body.Close()
	if len(schemaResp.Tables) == 0 {
		t.Fatal("expected non-empty tables from /api/schema")
	}

	// Query generation
	qBody := bytes.NewBufferString(`{"question":"List employee names","model":"standard"}`)
	resp, err = http.Post(ts.URL+"/api/query", "application/json", qBody)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /api/query, got %v (err=%v)", resp, err)
	}
	var qResp QueryResponse
	_ = json.NewDecoder(resp.Body).Decode(&qResp)
	resp.Body.Close()
	if qResp.SQL != "SELECT name FROM employees" {
		t.Fatalf("unexpected generated SQL: %s", qResp.SQL)
	}

	// Read-only SQL execution allowed for SELECT
	execBody := bytes.NewBufferString(`{"sql":"SELECT name FROM employees ORDER BY id"}`)
	resp, err = http.Post(ts.URL+"/api/execute", "application/json", execBody)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /api/execute, got %v (err=%v)", resp, err)
	}
	var execResp ExecuteResponse
	_ = json.NewDecoder(resp.Body).Decode(&execResp)
	resp.Body.Close()
	if len(execResp.Results) != 4 {
		t.Fatalf("expected 4 rows, got %d", len(execResp.Results))
	}

	// Unsafe SQL blocked with 403
	badExec := bytes.NewBufferString(`{"sql":"DROP TABLE employees"}`)
	resp, err = http.Post(ts.URL+"/api/execute", "application/json", badExec)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 on DROP TABLE, got %d", resp.StatusCode)
	}

	// Feedback & Stats
	fbBody := bytes.NewBufferString(`{"question":"List employee names","predicted_ra":"π name (employees)","generated_sql":"SELECT name FROM employees","rating":"2"}`)
	resp, err = http.Post(ts.URL+"/api/feedback", "application/json", fbBody)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /api/feedback, got %v", resp)
	}
	resp.Body.Close()

	resp, err = http.Get(ts.URL + "/api/stats")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /api/stats, got %v", resp)
	}
	var statsResp feedback.Stats
	_ = json.NewDecoder(resp.Body).Decode(&statsResp)
	resp.Body.Close()
	if statsResp.Total != 1 || statsResp.Ratings["2"] != 1 {
		t.Fatalf("unexpected stats: %+v", statsResp)
	}
}

func TestServerBearerAuthMiddleware(t *testing.T) {
	_, ts := setupTestServer(t, "secret-token")

	// /healthz remains open
	resp, _ := http.Get(ts.URL + "/healthz")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected /healthz open, got %d", resp.StatusCode)
	}
	resp.Body.Close()

	// /api/schema requires token
	resp, _ = http.Get(ts.URL + "/api/schema")
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", resp.StatusCode)
	}
	resp.Body.Close()

	req, _ := http.NewRequest(http.MethodGet, ts.URL+"/api/schema", nil)
	req.Header.Set("Authorization", "Bearer secret-token")
	resp, _ = http.DefaultClient.Do(req)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 with valid bearer token, got %d", resp.StatusCode)
	}
	resp.Body.Close()
}

func TestServerQueryExplicitSchemaOverride(t *testing.T) {
	conn, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })

	var capturedUserPrompt string
	mockLLM := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		for _, m := range body.Messages {
			if m.Role == "user" {
				capturedUserPrompt = m.Content
			}
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"choices": []map[string]interface{}{
				{
					"finish_reason": "stop",
					"message": map[string]interface{}{
						"role":    "assistant",
						"content": `{"ra":"π concert_name (concert)","explanation":"Lists concert names."}`,
					},
				},
			},
		})
	}))
	t.Cleanup(mockLLM.Close)

	cfg := config.DefaultConfig()
	cfg.Driver = "sqlite"
	cfg.Dialect = "sqlite"
	cfg.LLMProvider = "openai"
	cfg.LLMBaseURL = mockLLM.URL
	cfg.LLMAPIKey = "test-key"
	cfg.AgentEnableTools = true

	store := db.NewStoreWithDB(conn, cfg)
	if err := store.Seed(context.Background()); err != nil {
		t.Fatal(err)
	}

	srv := New(cfg, store, nil, feedback.NewStore(filepath.Join(t.TempDir(), "fb.jsonl")), slog.New(slog.NewJSONHandler(io.Discard, nil)))
	srv.staticDir = filepath.Join(t.TempDir(), "no-static")
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	payload := `{"question":"List concert names","db_id":"concert_singer","schema":"Table concert: (concert_id, concert_name)"}`
	resp, err := http.Post(ts.URL+"/api/query", "application/json", bytes.NewBufferString(payload))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %v (err=%v)", resp, err)
	}
	var qResp QueryResponse
	_ = json.NewDecoder(resp.Body).Decode(&qResp)
	resp.Body.Close()

	if qResp.SQL != "SELECT concert_name FROM concert" {
		t.Fatalf("unexpected SQL: %s", qResp.SQL)
	}
	if !bytes.Contains([]byte(capturedUserPrompt), []byte("Table concert")) {
		t.Fatalf("expected override schema in prompt, got %s", capturedUserPrompt)
	}
}
