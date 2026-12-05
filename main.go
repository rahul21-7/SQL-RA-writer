package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"ra-sql-agent/internal/agent"
	"ra-sql-agent/internal/config"
	"ra-sql-agent/internal/db"
	"ra-sql-agent/internal/feedback"
	"ra-sql-agent/internal/server"

	_ "github.com/glebarez/go-sqlite"
)

func askFeedback(reader *bufio.Reader, fbStore *feedback.Store, question, dbID, schemaInfo, ra, sql string) {
	fmt.Println("\n  Rating: [2=correct / 1=partial / 0=wrong / s=skip]")
	fmt.Print("  > ")
	raw, _ := reader.ReadString('\n')
	rating := strings.TrimSpace(strings.ToLower(raw))
	if rating == "s" || rating == "" {
		return
	}
	fmt.Print("  Comment: ")
	commentRaw, _ := reader.ReadString('\n')
	entry := feedback.Entry{
		Timestamp:    time.Now().Format(time.RFC3339),
		Question:     question,
		DBID:         dbID,
		SchemaInfo:   schemaInfo,
		PredictedRA:  ra,
		GeneratedSQL: sql,
		Rating:       rating,
		Comment:      strings.TrimSpace(commentRaw),
	}
	if err := fbStore.Save(entry); err != nil {
		fmt.Printf("  Could not save feedback: %v\n", err)
	}
}

func runAgentMode(reader *bufio.Reader, cfg *config.Config) {
	store, err := db.NewStore(cfg)
	if err != nil {
		fmt.Printf("Connection error: %v\n", err)
		return
	}
	defer store.Close()

	schemaObj, err := store.GetSchema(context.Background())
	if err != nil {
		fmt.Printf("Schema error: %v\n", err)
		return
	}
	schemaText := schemaObj.FormatRich()
	fmt.Println("\n--- Current Schema ---\n" + schemaText + "----------------------")
	fmt.Printf("Active LLM: %s (%s) | Tools: %v\n", cfg.LLMProvider, cfg.LLMModel, cfg.AgentEnableTools)

	ag := agent.NewAgent(cfg, nil, store, nil)
	fbStore := feedback.NewStore(cfg.FeedbackLogPath)

	for {
		fmt.Print("\nQuestion: ")
		question, _ := reader.ReadString('\n')
		question = strings.TrimSpace(question)
		if question == "exit" || question == "" {
			return
		}

		res, err := ag.GenerateQuery(context.Background(), agent.GenerateRequest{
			Question: question,
			DBID:     cfg.Dialect,
			Mode:     "standard",
		})
		if err != nil {
			fmt.Printf("Agent error: %v\n", err)
			continue
		}

		fmt.Printf("\nRA:  %s\nSQL: %s\n", res.RA, res.SQL)
		if len(res.RetrievedTables) > 0 {
			fmt.Printf("Tables: %s\n", strings.Join(res.RetrievedTables, ", "))
		}
		if len(res.ToolTrace) > 0 {
			fmt.Printf("Tool steps: %d\n", len(res.ToolTrace))
		}

		results, cols, truncated, err := store.ExecuteQuery(context.Background(), res.SQL)
		if err == nil {
			db.PrintResults(results, cols)
			if truncated {
				fmt.Println("  (output truncated to max row limit)")
			}
		} else {
			fmt.Printf("Query error: %v\n", err)
		}
		askFeedback(reader, fbStore, question, cfg.Dialect, schemaObj.FormatCompact(), res.RA, res.SQL)
	}
}

func main() {
	configPath := flag.String("config", "./config.json", "Path to config.json")
	portFlag := flag.Int("port", 0, "Override HTTP server port")
	noBrowser := flag.Bool("no-browser", false, "Do not auto-open browser in web mode")

	// Support legacy "ra-sql-agent web" positional subcommand as well as flags after it.
	var cmd string
	args := os.Args[1:]
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		cmd = strings.ToLower(args[0])
		_ = flag.CommandLine.Parse(args[1:])
	} else {
		flag.Parse()
	}

	cfg, err := config.Load(*configPath)
	if err != nil {
		fmt.Printf("Config warning: %v\n", err)
		cfg = config.DefaultConfig()
		config.ResolveDefaults(cfg)
	}
	if *portFlag > 0 {
		cfg.ServerPort = *portFlag
	}
	if *noBrowser {
		cfg.OpenBrowser = false
	}

	if cmd == "web" {
		server.StartWithConfig(cfg)
		return
	}
	if cmd == "agent" {
		runAgentMode(bufio.NewReader(os.Stdin), cfg)
		return
	}

	reader := bufio.NewReader(os.Stdin)
	fmt.Println("RA-SQL Agent Interface")
	fmt.Printf("Provider: %s (%s) | DB: %s\n", cfg.LLMProvider, cfg.LLMModel, cfg.Dialect)
	fmt.Println("Commands: agent, web, quit")

	for {
		fmt.Print("\n> ")
		cmdRaw, _ := reader.ReadString('\n')
		line := strings.TrimSpace(strings.ToLower(cmdRaw))

		switch line {
		case "agent":
			runAgentMode(reader, cfg)
		case "web":
			server.StartWithConfig(cfg)
		case "quit", "exit":
			return
		default:
			fmt.Println("Unknown command.")
		}
	}
}
