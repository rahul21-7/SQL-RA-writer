package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"ra-sql-agent/internal/config"
)

// ToolDefinition describes a callable function exposed to an LLM.
type ToolDefinition struct {
	Name        string                 `json:"name"`
	Description string                 `json:"description"`
	Parameters  map[string]interface{} `json:"parameters"`
}

// ToolCall represents a tool invocation requested by an LLM.
type ToolCall struct {
	ID               string `json:"id"`
	Name             string `json:"name"`
	Arguments        string `json:"arguments"` // Raw JSON object string
	ThoughtSignature string `json:"thought_signature,omitempty"`
}

// Message represents a single chat turn (system, user, assistant, or tool result).
type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content,omitempty"`
	Name       string     `json:"name,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
}

// ChatRequest encapsulates a provider-agnostic LLM chat request.
type ChatRequest struct {
	Model       string
	Messages    []Message
	Tools       []ToolDefinition
	MaxTokens   int
	Temperature float64
}

// ChatResponse encapsulates a provider-agnostic LLM response.
type ChatResponse struct {
	Content      string
	ToolCalls    []ToolCall
	FinishReason string
}

// Provider abstracts online (OpenAI, Gemini, Anthropic, OpenRouter, Groq) and local LLM servers.
type Provider interface {
	Name() string
	Model() string
	Chat(ctx context.Context, req ChatRequest) (ChatResponse, error)
}

// NewProvider constructs the configured LLM Provider from Config.
func NewProvider(cfg *config.Config) Provider {
	if cfg == nil {
		cfg = config.DefaultConfig()
		config.ResolveDefaults(cfg)
	}
	timeout := time.Duration(cfg.LLMTimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = 45 * time.Second
	}
	client := &http.Client{Timeout: timeout}

	switch strings.ToLower(cfg.LLMProvider) {
	case "gemini":
		return &GeminiProvider{
			baseURL: strings.TrimRight(cfg.LLMBaseURL, "/"),
			apiKey:  cfg.LLMAPIKey,
			model:   cfg.LLMModel,
			client:  client,
		}
	case "anthropic":
		return &AnthropicProvider{
			baseURL: strings.TrimRight(cfg.LLMBaseURL, "/"),
			apiKey:  cfg.LLMAPIKey,
			model:   cfg.LLMModel,
			client:  client,
		}
	case "local":
		return &OpenAICompatProvider{
			providerName:          "local",
			baseURL:               strings.TrimRight(cfg.LLMBaseURL, "/"),
			apiKey:                cfg.LLMAPIKey,
			model:                 cfg.LLMModel,
			client:                client,
			allowLegacyCompletion: true,
		}
	default: // "openai" or any OpenAI-compatible API
		return &OpenAICompatProvider{
			providerName: "openai",
			baseURL:      strings.TrimRight(cfg.LLMBaseURL, "/"),
			apiKey:       cfg.LLMAPIKey,
			model:        cfg.LLMModel,
			client:       client,
		}
	}
}

// OpenAICompatProvider calls /chat/completions (OpenAI, OpenRouter, Groq, Together, vLLM, Ollama, local).
type OpenAICompatProvider struct {
	providerName          string
	baseURL               string
	apiKey                string
	model                 string
	client                *http.Client
	allowLegacyCompletion bool
}

func (p *OpenAICompatProvider) Name() string  { return p.providerName }
func (p *OpenAICompatProvider) Model() string { return p.model }

func (p *OpenAICompatProvider) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	model := req.Model
	if model == "" {
		model = p.model
	}

	msgs := make([]map[string]interface{}, 0, len(req.Messages))
	for _, m := range req.Messages {
		entry := map[string]interface{}{
			"role": m.Role,
		}
		if m.Content != "" || len(m.ToolCalls) == 0 {
			entry["content"] = m.Content
		}
		if m.ToolCallID != "" {
			entry["tool_call_id"] = m.ToolCallID
		}
		if m.Name != "" && m.Role == "tool" {
			entry["name"] = m.Name
		}
		if len(m.ToolCalls) > 0 {
			tcs := make([]map[string]interface{}, 0, len(m.ToolCalls))
			for _, tc := range m.ToolCalls {
				tcs = append(tcs, map[string]interface{}{
					"id":   tc.ID,
					"type": "function",
					"function": map[string]interface{}{
						"name":      tc.Name,
						"arguments": tc.Arguments,
					},
				})
			}
			entry["tool_calls"] = tcs
		}
		msgs = append(msgs, entry)
	}

	payload := map[string]interface{}{
		"model":       model,
		"messages":    msgs,
		"max_tokens":  req.MaxTokens,
		"temperature": req.Temperature,
	}
	if len(req.Tools) > 0 {
		tools := make([]map[string]interface{}, 0, len(req.Tools))
		for _, t := range req.Tools {
			tools = append(tools, map[string]interface{}{
				"type": "function",
				"function": map[string]interface{}{
					"name":        t.Name,
					"description": t.Description,
					"parameters":  t.Parameters,
				},
			})
		}
		payload["tools"] = tools
		payload["tool_choice"] = "auto"
	}

	endpoint := p.baseURL + "/chat/completions"
	headers := map[string]string{"Content-Type": "application/json"}
	if p.apiKey != "" {
		headers["Authorization"] = "Bearer " + p.apiKey
	}

	body, status, err := doJSONPostWithRetry(ctx, p.client, endpoint, headers, payload)
	if err != nil {
		if p.allowLegacyCompletion && status == http.StatusNotFound {
			return p.legacyCompletion(ctx, req, model)
		}
		return ChatResponse{}, err
	}

	var parsed struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content   string `json:"content"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Type     string `json:"type"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil || len(parsed.Choices) == 0 {
		return ChatResponse{}, fmt.Errorf("invalid OpenAI-compatible response: %w", err)
	}

	choice := parsed.Choices[0]
	out := ChatResponse{
		Content:      choice.Message.Content,
		FinishReason: choice.FinishReason,
	}
	for _, tc := range choice.Message.ToolCalls {
		out.ToolCalls = append(out.ToolCalls, ToolCall{
			ID:        tc.ID,
			Name:      tc.Function.Name,
			Arguments: tc.Function.Arguments,
		})
	}
	return out, nil
}

func (p *OpenAICompatProvider) legacyCompletion(ctx context.Context, req ChatRequest, model string) (ChatResponse, error) {
	var promptBuilder strings.Builder
	for _, m := range req.Messages {
		promptBuilder.WriteString(m.Content)
		promptBuilder.WriteByte('\n')
	}
	payload := map[string]interface{}{
		"model":       model,
		"prompt":      strings.TrimSpace(promptBuilder.String()),
		"max_tokens":  req.MaxTokens,
		"temperature": req.Temperature,
		"stop":        "\n",
	}
	endpoint := p.baseURL + "/completions"
	headers := map[string]string{"Content-Type": "application/json"}
	if p.apiKey != "" {
		headers["Authorization"] = "Bearer " + p.apiKey
	}
	body, _, err := doJSONPostWithRetry(ctx, p.client, endpoint, headers, payload)
	if err != nil {
		return ChatResponse{}, err
	}
	var parsed struct {
		Choices []struct {
			Text string `json:"text"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil || len(parsed.Choices) == 0 {
		return ChatResponse{}, fmt.Errorf("invalid completion response")
	}
	return ChatResponse{Content: parsed.Choices[0].Text, FinishReason: "stop"}, nil
}

// GeminiProvider calls Google's native Gemini generateContent REST API with function calling.
type GeminiProvider struct {
	baseURL string
	apiKey  string
	model   string
	client  *http.Client
}

func (p *GeminiProvider) Name() string  { return "gemini" }
func (p *GeminiProvider) Model() string { return p.model }

func (p *GeminiProvider) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	model := req.Model
	if model == "" {
		model = p.model
	}

	var systemParts []map[string]string
	contents := make([]map[string]interface{}, 0, len(req.Messages))
	prevWasTool := false

	for _, m := range req.Messages {
		switch m.Role {
		case "system":
			prevWasTool = false
			if m.Content != "" {
				systemParts = append(systemParts, map[string]string{"text": m.Content})
			}
		case "user":
			prevWasTool = false
			contents = append(contents, map[string]interface{}{
				"role":  "user",
				"parts": []map[string]interface{}{{"text": m.Content}},
			})
		case "assistant":
			prevWasTool = false
			parts := make([]map[string]interface{}, 0)
			if m.Content != "" {
				parts = append(parts, map[string]interface{}{"text": m.Content})
			}
			for _, tc := range m.ToolCalls {
				var argsObj interface{}
				if err := json.Unmarshal([]byte(tc.Arguments), &argsObj); err != nil {
					argsObj = map[string]interface{}{}
				}
				fcPart := map[string]interface{}{
					"functionCall": map[string]interface{}{
						"name": tc.Name,
						"args": argsObj,
					},
				}
				if tc.ThoughtSignature != "" {
					fcPart["thoughtSignature"] = tc.ThoughtSignature
				}
				parts = append(parts, fcPart)
			}
			contents = append(contents, map[string]interface{}{
				"role":  "model",
				"parts": parts,
			})
		case "tool":
			var respObj interface{}
			if err := json.Unmarshal([]byte(m.Content), &respObj); err != nil {
				respObj = map[string]interface{}{"result": m.Content}
			}
			respPart := map[string]interface{}{
				"functionResponse": map[string]interface{}{
					"name":     m.Name,
					"response": respObj,
				},
			}
			if prevWasTool && len(contents) > 0 {
				existing := contents[len(contents)-1]["parts"].([]map[string]interface{})
				contents[len(contents)-1]["parts"] = append(existing, respPart)
			} else {
				contents = append(contents, map[string]interface{}{
					"role":  "user",
					"parts": []map[string]interface{}{respPart},
				})
				prevWasTool = true
			}
		}
	}

	payload := map[string]interface{}{
		"contents": contents,
		"generationConfig": map[string]interface{}{
			"temperature":     req.Temperature,
			"maxOutputTokens": req.MaxTokens,
		},
	}
	if len(systemParts) > 0 {
		payload["systemInstruction"] = map[string]interface{}{"parts": systemParts}
	}
	if len(req.Tools) > 0 {
		decls := make([]map[string]interface{}, 0, len(req.Tools))
		for _, t := range req.Tools {
			decls = append(decls, map[string]interface{}{
				"name":        t.Name,
				"description": t.Description,
				"parameters":  t.Parameters,
			})
		}
		payload["tools"] = []map[string]interface{}{{"functionDeclarations": decls}}
	}

	endpoint := fmt.Sprintf("%s/models/%s:generateContent", p.baseURL, model)
	headers := map[string]string{
		"Content-Type":   "application/json",
		"x-goog-api-key": p.apiKey,
	}

	body, _, err := doJSONPostWithRetry(ctx, p.client, endpoint, headers, payload)
	if err != nil {
		return ChatResponse{}, err
	}

	var parsed struct {
		Candidates []struct {
			FinishReason string `json:"finishReason"`
			Content      struct {
				Parts []struct {
					Text             string `json:"text"`
					Thought          bool   `json:"thought"`
					ThoughtSignature string `json:"thoughtSignature"`
					FunctionCall     *struct {
						Name string                 `json:"name"`
						Args map[string]interface{} `json:"args"`
					} `json:"functionCall"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil || len(parsed.Candidates) == 0 {
		return ChatResponse{}, fmt.Errorf("invalid Gemini response: %w", err)
	}

	cand := parsed.Candidates[0]
	var textParts []string
	var toolCalls []ToolCall
	for idx, part := range cand.Content.Parts {
		if part.Text != "" && !part.Thought {
			textParts = append(textParts, part.Text)
		}
		if part.FunctionCall != nil {
			argBytes, _ := json.Marshal(part.FunctionCall.Args)
			toolCalls = append(toolCalls, ToolCall{
				ID:               fmt.Sprintf("gemini_call_%d", idx),
				Name:             part.FunctionCall.Name,
				Arguments:        string(argBytes),
				ThoughtSignature: part.ThoughtSignature,
			})
		}
	}
	return ChatResponse{
		Content:      strings.Join(textParts, "\n"),
		ToolCalls:    toolCalls,
		FinishReason: cand.FinishReason,
	}, nil
}

// AnthropicProvider calls Anthropic's /messages API with native tool use.
type AnthropicProvider struct {
	baseURL string
	apiKey  string
	model   string
	client  *http.Client
}

func (p *AnthropicProvider) Name() string  { return "anthropic" }
func (p *AnthropicProvider) Model() string { return p.model }

func (p *AnthropicProvider) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	model := req.Model
	if model == "" {
		model = p.model
	}

	var systemPrompt string
	messages := make([]map[string]interface{}, 0, len(req.Messages))

	for _, m := range req.Messages {
		switch m.Role {
		case "system":
			if systemPrompt != "" {
				systemPrompt += "\n"
			}
			systemPrompt += m.Content
		case "user":
			messages = append(messages, map[string]interface{}{
				"role":    "user",
				"content": m.Content,
			})
		case "assistant":
			blocks := make([]map[string]interface{}, 0)
			if m.Content != "" {
				blocks = append(blocks, map[string]interface{}{"type": "text", "text": m.Content})
			}
			for _, tc := range m.ToolCalls {
				var inputObj interface{}
				if err := json.Unmarshal([]byte(tc.Arguments), &inputObj); err != nil {
					inputObj = map[string]interface{}{}
				}
				blocks = append(blocks, map[string]interface{}{
					"type":  "tool_use",
					"id":    tc.ID,
					"name":  tc.Name,
					"input": inputObj,
				})
			}
			messages = append(messages, map[string]interface{}{
				"role":    "assistant",
				"content": blocks,
			})
		case "tool":
			messages = append(messages, map[string]interface{}{
				"role": "user",
				"content": []map[string]interface{}{
					{
						"type":        "tool_result",
						"tool_use_id": m.ToolCallID,
						"content":     m.Content,
					},
				},
			})
		}
	}

	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 1024
	}
	payload := map[string]interface{}{
		"model":       model,
		"max_tokens":  maxTokens,
		"temperature": req.Temperature,
		"messages":    messages,
	}
	if systemPrompt != "" {
		payload["system"] = systemPrompt
	}
	if len(req.Tools) > 0 {
		tools := make([]map[string]interface{}, 0, len(req.Tools))
		for _, t := range req.Tools {
			tools = append(tools, map[string]interface{}{
				"name":         t.Name,
				"description":  t.Description,
				"input_schema": t.Parameters,
			})
		}
		payload["tools"] = tools
	}

	endpoint := p.baseURL + "/messages"
	headers := map[string]string{
		"Content-Type":      "application/json",
		"x-api-key":         p.apiKey,
		"anthropic-version": "2023-06-01",
	}

	body, _, err := doJSONPostWithRetry(ctx, p.client, endpoint, headers, payload)
	if err != nil {
		return ChatResponse{}, err
	}

	var parsed struct {
		StopReason string `json:"stop_reason"`
		Content    []struct {
			Type  string                 `json:"type"`
			Text  string                 `json:"text"`
			ID    string                 `json:"id"`
			Name  string                 `json:"name"`
			Input map[string]interface{} `json:"input"`
		} `json:"content"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return ChatResponse{}, fmt.Errorf("invalid Anthropic response: %w", err)
	}

	var textParts []string
	var toolCalls []ToolCall
	for _, block := range parsed.Content {
		switch block.Type {
		case "text":
			textParts = append(textParts, block.Text)
		case "tool_use":
			argBytes, _ := json.Marshal(block.Input)
			toolCalls = append(toolCalls, ToolCall{
				ID:        block.ID,
				Name:      block.Name,
				Arguments: string(argBytes),
			})
		}
	}
	return ChatResponse{
		Content:      strings.Join(textParts, "\n"),
		ToolCalls:    toolCalls,
		FinishReason: parsed.StopReason,
	}, nil
}

func doJSONPostWithRetry(ctx context.Context, client *http.Client, url string, headers map[string]string, payload interface{}) ([]byte, int, error) {
	rawBody, err := json.Marshal(payload)
	if err != nil {
		return nil, 0, err
	}

	const maxAttempts = 3
	var lastErr error
	var lastStatus int

	for attempt := 0; attempt < maxAttempts; attempt++ {
		if attempt > 0 {
			backoff := time.Duration(1<<uint(attempt-1)) * 250 * time.Millisecond
			select {
			case <-ctx.Done():
				return nil, lastStatus, ctx.Err()
			case <-time.After(backoff):
			}
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(rawBody))
		if err != nil {
			return nil, 0, err
		}
		for k, v := range headers {
			req.Header.Set(k, v)
		}

		resp, err := client.Do(req)
		if err != nil {
			lastErr = fmt.Errorf("LLM request failed: %w", err)
			continue
		}

		body, readErr := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
		resp.Body.Close()
		lastStatus = resp.StatusCode

		if readErr != nil {
			lastErr = readErr
			continue
		}
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			return body, resp.StatusCode, nil
		}

		lastErr = fmt.Errorf("LLM API error (status %d): %s", resp.StatusCode, strings.TrimSpace(string(body)))
		// Retry only transient rate limits or server errors.
		if resp.StatusCode != http.StatusTooManyRequests && resp.StatusCode < 500 {
			return nil, resp.StatusCode, lastErr
		}
	}
	return nil, lastStatus, lastErr
}
