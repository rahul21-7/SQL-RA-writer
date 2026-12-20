package server

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"ra-sql-agent/internal/agent"
	"ra-sql-agent/internal/config"
	"ra-sql-agent/internal/db"
	"ra-sql-agent/internal/feedback"
	"ra-sql-agent/internal/retrieval"
	"runtime"
	"strings"
	"syscall"
	"time"
)

// QueryRequest is the payload for POST /api/query.
type QueryRequest struct {
	Question string `json:"question"`
	DBID     string `json:"db_id"`
	Model    string `json:"model"`
	Schema   string `json:"schema,omitempty"`
}

// QueryResponse is the payload returned by POST /api/query.
type QueryResponse struct {
	RA              string                 `json:"ra"`
	SQL             string                 `json:"sql"`
	Explanation     string                 `json:"explanation,omitempty"`
	RetrievedTables []string               `json:"retrieved_tables,omitempty"`
	ToolTrace       []agent.ToolTraceEntry `json:"tool_trace,omitempty"`
	Provider        string                 `json:"provider"`
	Model           string                 `json:"model"`
	Warnings        []string               `json:"warnings,omitempty"`
}

// ExecuteRequest is the payload for POST /api/execute.
type ExecuteRequest struct {
	SQL string `json:"sql"`
}

// ExecuteResponse is the payload returned by POST /api/execute.
type ExecuteResponse struct {
	Results   []map[string]interface{} `json:"results"`
	Columns   []string                 `json:"columns"`
	Truncated bool                     `json:"truncated,omitempty"`
	Error     string                   `json:"error,omitempty"`
}

// SchemaResponse is returned by GET /api/schema.
type SchemaResponse struct {
	Schema  string         `json:"schema"`
	Dialect string         `json:"dialect"`
	Tables  []db.TableInfo `json:"tables,omitempty"`
}

// Server encapsulates the production HTTP server dependencies.
type Server struct {
	cfg       *config.Config
	store     *db.Store
	agent     *agent.Agent
	retriever *retrieval.Retriever
	feedback  *feedback.Store
	logger    *slog.Logger
	staticDir string
}

// New constructs a Server from Config and dependencies.
func New(cfg *config.Config, store *db.Store, ag *agent.Agent, fb *feedback.Store, logger *slog.Logger) *Server {
	if cfg == nil {
		cfg = config.DefaultConfig()
		config.ResolveDefaults(cfg)
	}
	if logger == nil {
		logger = slog.New(slog.NewJSONHandler(os.Stdout, nil))
	}
	if fb == nil {
		fb = feedback.NewStore(cfg.FeedbackLogPath)
	}
	ret := retrieval.NewRetriever(retrieval.EmbeddingConfig{
		BaseURL: cfg.EmbeddingBaseURL,
		APIKey:  cfg.EmbeddingAPIKey,
		Model:   cfg.EmbeddingModel,
	})
	if ag == nil {
		ag = agent.NewAgent(cfg, nil, store, ret)
	}
	return &Server{
		cfg:       cfg,
		store:     store,
		agent:     ag,
		retriever: ret,
		feedback:  fb,
		logger:    logger,
		staticDir: "./static",
	}
}

// Handler builds the HTTP router wrapped in production middleware.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()

	if _, err := os.Stat(s.staticDir); err == nil {
		mux.Handle("/", http.FileServer(http.Dir(s.staticDir)))
	}

	mux.HandleFunc("GET /healthz", s.handleHealth)
	mux.HandleFunc("GET /readyz", s.handleReady)
	mux.HandleFunc("POST /api/query", s.handleQuery)
	mux.HandleFunc("POST /api/execute", s.handleExecute)
	mux.HandleFunc("POST /api/feedback", s.handleFeedback)
	mux.HandleFunc("POST /api/seed", s.handleSeed)
	mux.HandleFunc("GET /api/stats", s.handleStats)
	mux.HandleFunc("GET /api/schema", s.handleGetSchema)
	mux.HandleFunc("GET /api/benchmarks", s.handleBenchmarks)

	return s.withMiddleware(mux)
}

// Start initializes dependencies from config.json/env and runs the HTTP server with graceful shutdown.
func Start(port int) {
	cfg, err := config.Load("./config.json")
	if err != nil {
		slog.Warn("config load warning, using defaults", "error", err)
		cfg = config.DefaultConfig()
		config.ResolveDefaults(cfg)
	}
	if port > 0 {
		cfg.ServerPort = port
	}
	StartWithConfig(cfg)
}

// StartWithConfig starts the production HTTP server using the given Config.
func StartWithConfig(cfg *config.Config) {
	logger := slog.New(slog.NewJSONHandler(os.Stdout, nil))

	store, err := db.NewStore(cfg)
	if err != nil {
		logger.Warn("database unavailable at startup; /readyz will report degraded until DB is reachable", "error", err)
	} else {
		defer store.Close()
	}

	srv := New(cfg, store, nil, nil, logger)
	httpSrv := &http.Server{
		Addr:              fmt.Sprintf(":%d", cfg.ServerPort),
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       30 * time.Second,
		WriteTimeout:      90 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	logger.Info("starting SQL Forge server",
		"port", cfg.ServerPort,
		"provider", cfg.LLMProvider,
		"model", cfg.LLMModel,
		"dialect", cfg.Dialect,
		"tools_enabled", cfg.AgentEnableTools,
		"read_only_exec", !cfg.DBAllowWrite,
	)

	if cfg.OpenBrowser {
		go func() {
			time.Sleep(500 * time.Millisecond)
			openBrowser(fmt.Sprintf("http://localhost:%d", cfg.ServerPort))
		}()
	}

	errCh := make(chan error, 1)
	go func() {
		if err := httpSrv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	select {
	case err := <-errCh:
		if err != nil {
			logger.Error("server exited with error", "error", err)
			os.Exit(1)
		}
	case sig := <-sigCh:
		logger.Info("shutting down gracefully", "signal", sig.String())
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := httpSrv.Shutdown(ctx); err != nil {
			logger.Error("forced shutdown", "error", err)
		}
	}
}

func (s *Server) withMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()

		// Recover from panics cleanly.
		defer func() {
			if rec := recover(); rec != nil {
				s.logger.Error("panic recovered", "panic", rec, "path", r.URL.Path)
				writeJSONError(w, http.StatusInternalServerError, "internal server error")
			}
		}()

		// CORS headers.
		if s.cfg.CORSOrigin != "" {
			w.Header().Set("Access-Control-Allow-Origin", s.cfg.CORSOrigin)
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		}
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}

		// Optional Bearer authentication for /api/* routes.
		if s.cfg.APIAuthToken != "" && strings.HasPrefix(r.URL.Path, "/api/") {
			auth := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
			if subtle.ConstantTimeCompare([]byte(auth), []byte(s.cfg.APIAuthToken)) != 1 {
				writeJSONError(w, http.StatusUnauthorized, "unauthorized")
				return
			}
		}

		// Cap JSON request body size to 1MB.
		if r.Body != nil {
			r.Body = http.MaxBytesReader(w, r.Body, 1<<20)
		}

		sw := &statusWriter{ResponseWriter: w, status: http.StatusOK}
		next.ServeHTTP(sw, r)

		s.logger.Info("http_request",
			"method", r.Method,
			"path", r.URL.Path,
			"status", sw.status,
			"duration_ms", time.Since(start).Milliseconds(),
		)
	})
}

type statusWriter struct {
	http.ResponseWriter
	status int
}

func (sw *statusWriter) WriteHeader(code int) {
	sw.status = code
	sw.ResponseWriter.WriteHeader(code)
}

func writeJSON(w http.ResponseWriter, status int, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]interface{}{
		"status":        "ok",
		"provider":      s.cfg.LLMProvider,
		"model":         s.cfg.LLMModel,
		"tools_enabled": s.cfg.AgentEnableTools,
	})
}

func (s *Server) handleReady(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{
			"status": "unavailable",
			"error":  "database store not initialized",
		})
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
	defer cancel()
	if err := s.store.Ping(ctx); err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{
			"status": "unavailable",
			"error":  err.Error(),
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{
		"status":  "ready",
		"dialect": s.store.Dialect(),
	})
}

func (s *Server) handleQuery(w http.ResponseWriter, r *http.Request) {
	var req QueryRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid JSON payload: "+err.Error())
		return
	}
	if strings.TrimSpace(req.Question) == "" {
		writeJSONError(w, http.StatusBadRequest, "question is required")
		return
	}

	res, err := s.agent.GenerateQuery(r.Context(), agent.GenerateRequest{
		Question: req.Question,
		DBID:     req.DBID,
		Schema:   req.Schema,
		Mode:     req.Model,
	})
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, fmt.Sprintf("AI error: %v", err))
		return
	}

	writeJSON(w, http.StatusOK, QueryResponse{
		RA:              res.RA,
		SQL:             res.SQL,
		Explanation:     res.Explanation,
		RetrievedTables: res.RetrievedTables,
		ToolTrace:       res.ToolTrace,
		Provider:        res.Provider,
		Model:           res.Model,
		Warnings:        res.Warnings,
	})
}

func (s *Server) handleExecute(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		writeJSON(w, http.StatusServiceUnavailable, ExecuteResponse{Error: "database not connected"})
		return
	}
	var req ExecuteRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid JSON payload: "+err.Error())
		return
	}

	results, cols, truncated, err := s.store.ExecuteQuery(r.Context(), req.SQL)
	if err != nil {
		status := http.StatusOK
		if strings.Contains(err.Error(), "permitted") || strings.Contains(err.Error(), "forbidden") || strings.Contains(err.Error(), "multiple SQL") {
			status = http.StatusForbidden
		}
		writeJSON(w, status, ExecuteResponse{Error: err.Error()})
		return
	}

	writeJSON(w, http.StatusOK, ExecuteResponse{
		Results:   results,
		Columns:   cols,
		Truncated: truncated,
	})
}

func (s *Server) handleStats(w http.ResponseWriter, r *http.Request) {
	stats, err := s.feedback.Stats()
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, stats)
}

func (s *Server) handleFeedback(w http.ResponseWriter, r *http.Request) {
	var entry feedback.Entry
	if err := json.NewDecoder(r.Body).Decode(&entry); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid JSON payload: "+err.Error())
		return
	}
	if entry.SchemaInfo == "" && s.store != nil {
		if schema, err := s.store.GetSchema(r.Context()); err == nil {
			entry.SchemaInfo = schema.FormatCompact()
		}
	}
	if entry.DBID == "" && s.store != nil {
		entry.DBID = s.store.Dialect()
	}

	if err := s.feedback.Save(entry); err != nil {
		status := http.StatusInternalServerError
		if strings.Contains(err.Error(), "invalid rating") {
			status = http.StatusBadRequest
		}
		writeJSONError(w, status, err.Error())
		return
	}

	writeJSON(w, http.StatusOK, map[string]string{"status": "saved"})
}

func (s *Server) handleSeed(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "database not connected")
		return
	}
	if err := s.store.Seed(r.Context()); err != nil {
		writeJSONError(w, http.StatusInternalServerError, fmt.Sprintf("seeding failed: %v", err))
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "seeded"})
}

func (s *Server) handleBenchmarks(w http.ResponseWriter, r *http.Request) {
	qwenData, _ := os.ReadFile("results_qwen.json")
	llamaData, _ := os.ReadFile("results_llama.json")

	var qwen, llama interface{}
	_ = json.Unmarshal(qwenData, &qwen)
	_ = json.Unmarshal(llamaData, &llama)

	writeJSON(w, http.StatusOK, map[string]interface{}{
		"qwen":  qwen,
		"llama": llama,
	})
}

func (s *Server) handleGetSchema(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "database not connected")
		return
	}
	schema, err := s.store.GetSchema(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}

	tables := schema.Tables
	formatted := schema.FormatRich()
	if q := strings.TrimSpace(r.URL.Query().Get("q")); q != "" {
		tables = s.retriever.RetrieveTables(r.Context(), q, schema, s.cfg.SchemaTopK)
		formatted = db.FormatTablesRich(tables)
	}

	writeJSON(w, http.StatusOK, SchemaResponse{
		Schema:  formatted,
		Dialect: schema.Dialect,
		Tables:  tables,
	})
}

func openBrowser(url string) {
	var err error
	switch runtime.GOOS {
	case "linux":
		err = exec.Command("xdg-open", url).Start()
	case "windows":
		err = exec.Command("rundll32", "url.dll,FileProtocolHandler", url).Start()
	case "darwin":
		err = exec.Command("open", url).Start()
	default:
		err = fmt.Errorf("unsupported platform")
	}
	if err != nil {
		slog.Warn("could not open browser", "error", err)
	}
}
