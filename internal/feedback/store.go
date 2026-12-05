package feedback

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// Entry represents a single human feedback record compatible with train_rl.py (ORPO).
type Entry struct {
	Timestamp    string `json:"timestamp"`
	Question     string `json:"question"`
	DBID         string `json:"db_id"`
	SchemaInfo   string `json:"schema_info"`
	PredictedRA  string `json:"predicted_ra"`
	GeneratedSQL string `json:"generated_sql"`
	Rating       string `json:"rating"` // "2" (correct), "1" (partial), "0" (wrong)
	Comment      string `json:"comment"`
}

// Stats summarizes collected alignment feedback.
type Stats struct {
	Total       int            `json:"total"`
	Ratings     map[string]int `json:"ratings"`
	AccuracyPct float64        `json:"accuracy_pct"`
}

// Store provides thread-safe JSONL persistence for feedback entries.
type Store struct {
	path string
	mu   sync.Mutex
}

// NewStore creates a feedback Store backed by path.
func NewStore(path string) *Store {
	if path == "" {
		path = "feedback_log.jsonl"
	}
	return &Store{path: path}
}

// Save validates and appends a feedback entry to the JSONL log safely.
func (s *Store) Save(entry Entry) error {
	if entry.Rating != "0" && entry.Rating != "1" && entry.Rating != "2" {
		return fmt.Errorf("invalid rating %q: must be '0', '1', or '2'", entry.Rating)
	}
	if entry.Timestamp == "" {
		entry.Timestamp = time.Now().Format(time.RFC3339)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if dir := filepath.Dir(s.path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0755); err != nil {
			return err
		}
	}

	f, err := os.OpenFile(s.path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	defer f.Close()

	return json.NewEncoder(f).Encode(entry)
}

// Stats reads the feedback log and computes rating counts and accuracy percentage.
func (s *Store) Stats() (Stats, error) {
	stats := Stats{
		Ratings: map[string]int{"2": 0, "1": 0, "0": 0},
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	f, err := os.Open(s.path)
	if err != nil {
		if os.IsNotExist(err) {
			return stats, nil
		}
		return stats, err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	// Support large schema_info lines up to 1MB
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		var entry struct {
			Rating string `json:"rating"`
		}
		if err := json.Unmarshal(line, &entry); err == nil {
			stats.Ratings[entry.Rating]++
			stats.Total++
		}
	}
	if err := scanner.Err(); err != nil {
		return stats, err
	}

	if stats.Total > 0 {
		weighted := float64(stats.Ratings["2"]) + 0.5*float64(stats.Ratings["1"])
		stats.AccuracyPct = float64(int((weighted/float64(stats.Total))*1000+0.5)) / 10.0
	}
	return stats, nil
}
