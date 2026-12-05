package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadDefaultsAndEnvOverrides(t *testing.T) {
	t.Setenv("DB_DRIVER", "postgres")
	t.Setenv("DB_DSN", "host=db port=5432 dbname=prod")
	t.Setenv("GEMINI_API_KEY", "gem-secret-key")
	t.Setenv("PORT", "9090")
	t.Setenv("AGENT_MAX_STEPS", "7")

	cfg, err := Load(filepath.Join(t.TempDir(), "missing.json"))
	if err != nil {
		t.Fatalf("unexpected Load error: %v", err)
	}
	if cfg.Driver != "postgres" || cfg.Dialect != "postgres" {
		t.Fatalf("expected postgres driver/dialect, got %s/%s", cfg.Driver, cfg.Dialect)
	}
	if cfg.LLMProvider != "gemini" {
		t.Fatalf("expected auto-resolved gemini provider, got %s", cfg.LLMProvider)
	}
	if cfg.LLMAPIKey != "gem-secret-key" {
		t.Fatalf("expected GEMINI_API_KEY, got %q", cfg.LLMAPIKey)
	}
	if cfg.ServerPort != 9090 || cfg.AgentMaxSteps != 7 {
		t.Fatalf("unexpected port/steps: %d / %d", cfg.ServerPort, cfg.AgentMaxSteps)
	}
}

func TestLoadJSONConfig(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	content := `{
		"driver": "mysql",
		"dsn": "user:pass@tcp(127.0.0.1:3306)/app",
		"llm_provider": "anthropic",
		"llm_api_key": "sk-ant-123",
		"db_allow_write": false
	}`
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatal(err)
	}

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if cfg.Driver != "mysql" || cfg.Dialect != "mysql" {
		t.Fatalf("unexpected driver/dialect: %s/%s", cfg.Driver, cfg.Dialect)
	}
	if cfg.LLMProvider != "anthropic" || cfg.LLMModel != "claude-sonnet-4-20250514" {
		t.Fatalf("unexpected anthropic resolution: %s / %s", cfg.LLMProvider, cfg.LLMModel)
	}
}
