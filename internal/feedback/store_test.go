package feedback

import (
	"path/filepath"
	"sync"
	"testing"
)

func TestStoreConcurrentSaveAndStats(t *testing.T) {
	path := filepath.Join(t.TempDir(), "feedback.jsonl")
	store := NewStore(path)

	var wg sync.WaitGroup
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			rating := "2"
			if idx%2 == 1 {
				rating = "1"
			}
			if err := store.Save(Entry{
				Question:     "List employees",
				PredictedRA:  "π name (employees)",
				GeneratedSQL: "SELECT name FROM employees",
				Rating:       rating,
			}); err != nil {
				t.Errorf("Save failed: %v", err)
			}
		}(i)
	}
	wg.Wait()

	if err := store.Save(Entry{Rating: "9"}); err == nil {
		t.Fatal("expected error for invalid rating")
	}

	stats, err := store.Stats()
	if err != nil {
		t.Fatalf("Stats failed: %v", err)
	}
	if stats.Total != 10 || stats.Ratings["2"] != 5 || stats.Ratings["1"] != 5 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
	if stats.AccuracyPct != 75.0 {
		t.Fatalf("expected 75.0%% accuracy, got %.1f%%", stats.AccuracyPct)
	}
}
