package config

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
)

// Config holds all runtime configuration for the SQL Forge backend,
// database pool, LLM provider, schema retrieval, and HTTP server.
type Config struct {
	// Database settings
	Driver               string `json:"driver"`
	DSN                  string `json:"dsn"`
	Dialect              string `json:"dialect"`
	DBMaxOpenConns       int    `json:"db_max_open_conns"`
	DBMaxIdleConns       int    `json:"db_max_idle_conns"`
	DBConnMaxLifetimeSec int    `json:"db_conn_max_lifetime_sec"`
	DBQueryTimeoutSec    int    `json:"db_query_timeout_sec"`
	DBMaxRows            int    `json:"db_max_rows"`
	DBAllowWrite         bool   `json:"db_allow_write"`

	// LLM Provider & Agent settings
	LLMProvider      string  `json:"llm_provider"` // "auto", "openai", "gemini", "anthropic", "local"
	LLMBaseURL       string  `json:"llm_base_url"`
	LLMAPIKey        string  `json:"llm_api_key"`
	LLMModel         string  `json:"llm_model"`
	LLMTimeoutSec    int     `json:"llm_timeout_sec"`
	LLMMaxTokens     int     `json:"llm_max_tokens"`
	LLMTemperature   float64 `json:"llm_temperature"`
	AgentMaxSteps    int     `json:"agent_max_steps"`
	AgentEnableTools bool    `json:"agent_enable_tools"`

	// Optional Embedding API settings for semantic schema retrieval
	EmbeddingBaseURL string `json:"embedding_base_url"`
	EmbeddingAPIKey  string `json:"embedding_api_key"`
	EmbeddingModel   string `json:"embedding_model"`

	// Schema retrieval & caching
	SchemaCacheTTLSec int `json:"schema_cache_ttl_sec"`
	SchemaTopK        int `json:"schema_top_k"`

	// HTTP Server & Persistence
	ServerPort      int    `json:"server_port"`
	OpenBrowser     bool   `json:"open_browser"`
	CORSOrigin      string `json:"cors_origin"`
	APIAuthToken    string `json:"api_auth_token"`
	FeedbackLogPath string `json:"feedback_log_path"`
}

// DefaultConfig returns a Config populated with safe production defaults.
func DefaultConfig() *Config {
	return &Config{
		Driver:               "sqlite",
		DSN:                  "forge.db",
		Dialect:              "sqlite",
		DBMaxOpenConns:       10,
		DBMaxIdleConns:       5,
		DBConnMaxLifetimeSec: 300,
		DBQueryTimeoutSec:    15,
		DBMaxRows:            500,
		DBAllowWrite:         false,

		LLMProvider:      "auto",
		LLMTimeoutSec:    45,
		LLMMaxTokens:     1024,
		LLMTemperature:   0.0,
		AgentMaxSteps:    5,
		AgentEnableTools: true,

		SchemaCacheTTLSec: 60,
		SchemaTopK:        6,

		ServerPort:      8080,
		OpenBrowser:     false,
		CORSOrigin:      "*",
		FeedbackLogPath: "feedback_log.jsonl",
	}
}

// Load reads configuration from a JSON file (if present) and applies
// environment variable overrides, resolving provider defaults afterwards.
func Load(path string) (*Config, error) {
	cfg := DefaultConfig()
	cfg.Dialect = "" // Allow JSON driver or DB_DRIVER to populate Dialect via ResolveDefaults unless explicitly set.

	if path != "" {
		data, err := os.ReadFile(path)
		if err == nil {
			if err := json.Unmarshal(data, cfg); err != nil {
				return nil, fmt.Errorf("invalid config file %s: %w", path, err)
			}
		} else if !os.IsNotExist(err) {
			return nil, fmt.Errorf("failed to read config file %s: %w", path, err)
		}
	}

	applyEnvOverrides(cfg)
	ResolveDefaults(cfg)
	return cfg, nil
}

// ResolveDefaults normalizes dialect, LLM provider, base URL, API key, and model defaults.
func ResolveDefaults(cfg *Config) {
	if cfg.Dialect == "" {
		cfg.Dialect = cfg.Driver
	}
	cfg.Driver = strings.ToLower(strings.TrimSpace(cfg.Driver))
	cfg.Dialect = strings.ToLower(strings.TrimSpace(cfg.Dialect))

	if cfg.DBMaxOpenConns <= 0 {
		cfg.DBMaxOpenConns = 10
	}
	if cfg.DBMaxIdleConns <= 0 {
		cfg.DBMaxIdleConns = 5
	}
	if cfg.DBQueryTimeoutSec <= 0 {
		cfg.DBQueryTimeoutSec = 15
	}
	if cfg.DBMaxRows <= 0 {
		cfg.DBMaxRows = 500
	}
	if cfg.LLMTimeoutSec <= 0 {
		cfg.LLMTimeoutSec = 45
	}
	if cfg.LLMMaxTokens <= 0 {
		cfg.LLMMaxTokens = 1024
	}
	if cfg.AgentMaxSteps <= 0 {
		cfg.AgentMaxSteps = 5
	}
	if cfg.SchemaTopK <= 0 {
		cfg.SchemaTopK = 6
	}
	if cfg.ServerPort <= 0 {
		cfg.ServerPort = 8080
	}
	if cfg.FeedbackLogPath == "" {
		cfg.FeedbackLogPath = "feedback_log.jsonl"
	}

	provider := strings.ToLower(strings.TrimSpace(cfg.LLMProvider))
	if provider == "" || provider == "auto" {
		switch {
		case cfg.LLMAPIKey != "" && strings.Contains(strings.ToLower(cfg.LLMBaseURL), "generativelanguage.googleapis.com"):
			provider = "gemini"
		case cfg.LLMAPIKey != "" && strings.Contains(strings.ToLower(cfg.LLMBaseURL), "anthropic.com"):
			provider = "anthropic"
		case cfg.LLMAPIKey != "" || os.Getenv("OPENAI_API_KEY") != "":
			provider = "openai"
		case os.Getenv("GEMINI_API_KEY") != "":
			provider = "gemini"
		case os.Getenv("ANTHROPIC_API_KEY") != "":
			provider = "anthropic"
		default:
			provider = "local"
		}
	}
	cfg.LLMProvider = provider

	switch provider {
	case "openai":
		if cfg.LLMAPIKey == "" {
			cfg.LLMAPIKey = os.Getenv("OPENAI_API_KEY")
		}
		if cfg.LLMBaseURL == "" {
			cfg.LLMBaseURL = "https://api.openai.com/v1"
		}
		if cfg.LLMModel == "" {
			cfg.LLMModel = "gpt-4o-mini"
		}
	case "gemini":
		if cfg.LLMAPIKey == "" {
			cfg.LLMAPIKey = os.Getenv("GEMINI_API_KEY")
		}
		if cfg.LLMBaseURL == "" {
			cfg.LLMBaseURL = "https://generativelanguage.googleapis.com/v1beta"
		}
		if cfg.LLMModel == "" {
			cfg.LLMModel = "gemini-3.5-flash-lite"
		}
	case "anthropic":
		if cfg.LLMAPIKey == "" {
			cfg.LLMAPIKey = os.Getenv("ANTHROPIC_API_KEY")
		}
		if cfg.LLMBaseURL == "" {
			cfg.LLMBaseURL = "https://api.anthropic.com/v1"
		}
		if cfg.LLMModel == "" {
			cfg.LLMModel = "claude-sonnet-4-20250514"
		}
	default: // "local" or custom OpenAI-compatible server
		if cfg.LLMBaseURL == "" {
			cfg.LLMBaseURL = "http://localhost:8000/v1"
		}
		if cfg.LLMModel == "" {
			cfg.LLMModel = "Llama-3.2-1B"
		}
	}
}

func applyEnvOverrides(cfg *Config) {
	if v := os.Getenv("DB_DRIVER"); v != "" {
		cfg.Driver = v
		if os.Getenv("DB_DIALECT") == "" {
			cfg.Dialect = v
		}
	}
	if v := os.Getenv("DB_DSN"); v != "" {
		cfg.DSN = v
	}
	if v := os.Getenv("DB_DIALECT"); v != "" {
		cfg.Dialect = v
	}
	if v, ok := envInt("DB_MAX_OPEN_CONNS"); ok {
		cfg.DBMaxOpenConns = v
	}
	if v, ok := envInt("DB_MAX_IDLE_CONNS"); ok {
		cfg.DBMaxIdleConns = v
	}
	if v, ok := envInt("DB_CONN_MAX_LIFETIME_SEC"); ok {
		cfg.DBConnMaxLifetimeSec = v
	}
	if v, ok := envInt("DB_QUERY_TIMEOUT_SEC"); ok {
		cfg.DBQueryTimeoutSec = v
	}
	if v, ok := envInt("DB_MAX_ROWS"); ok {
		cfg.DBMaxRows = v
	}
	if v, ok := envBool("DB_ALLOW_WRITE"); ok {
		cfg.DBAllowWrite = v
	}

	if v := os.Getenv("LLM_PROVIDER"); v != "" {
		cfg.LLMProvider = v
	}
	if v := os.Getenv("LLM_BASE_URL"); v != "" {
		cfg.LLMBaseURL = v
	}
	if v := os.Getenv("LLM_API_KEY"); v != "" {
		cfg.LLMAPIKey = v
	}
	if v := os.Getenv("LLM_MODEL"); v != "" {
		cfg.LLMModel = v
	}
	if v, ok := envInt("LLM_TIMEOUT_SEC"); ok {
		cfg.LLMTimeoutSec = v
	}
	if v, ok := envInt("LLM_MAX_TOKENS"); ok {
		cfg.LLMMaxTokens = v
	}
	if v, ok := envFloat("LLM_TEMPERATURE"); ok {
		cfg.LLMTemperature = v
	}
	if v, ok := envInt("AGENT_MAX_STEPS"); ok {
		cfg.AgentMaxSteps = v
	}
	if v, ok := envBool("AGENT_ENABLE_TOOLS"); ok {
		cfg.AgentEnableTools = v
	}

	if v := os.Getenv("EMBEDDING_BASE_URL"); v != "" {
		cfg.EmbeddingBaseURL = v
	}
	if v := os.Getenv("EMBEDDING_API_KEY"); v != "" {
		cfg.EmbeddingAPIKey = v
	}
	if v := os.Getenv("EMBEDDING_MODEL"); v != "" {
		cfg.EmbeddingModel = v
	}

	if v, ok := envInt("SCHEMA_CACHE_TTL_SEC"); ok {
		cfg.SchemaCacheTTLSec = v
	}
	if v, ok := envInt("SCHEMA_TOP_K"); ok {
		cfg.SchemaTopK = v
	}

	if v, ok := envInt("PORT"); ok {
		cfg.ServerPort = v
	}
	if v, ok := envBool("OPEN_BROWSER"); ok {
		cfg.OpenBrowser = v
	}
	if v := os.Getenv("CORS_ORIGIN"); v != "" {
		cfg.CORSOrigin = v
	}
	if v := os.Getenv("API_AUTH_TOKEN"); v != "" {
		cfg.APIAuthToken = v
	}
	if v := os.Getenv("FEEDBACK_LOG_PATH"); v != "" {
		cfg.FeedbackLogPath = v
	}
}

func envInt(key string) (int, bool) {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return 0, false
	}
	val, err := strconv.Atoi(raw)
	if err != nil {
		return 0, false
	}
	return val, true
}

func envFloat(key string) (float64, bool) {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return 0, false
	}
	val, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return 0, false
	}
	return val, true
}

func envBool(key string) (bool, bool) {
	raw := strings.TrimSpace(strings.ToLower(os.Getenv(key)))
	if raw == "" {
		return false, false
	}
	val, err := strconv.ParseBool(raw)
	if err != nil {
		return false, false
	}
	return val, true
}
