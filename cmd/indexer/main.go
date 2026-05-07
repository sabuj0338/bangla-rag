// indexer/main.go
// Run once to generate BGE-M3 embeddings for all products.
// BGE-M3 supports Bengali natively — replacing nomic-embed-text.
// Usage: go run ./cmd/indexer
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"strings"
	"time"
	"unicode"

	"github.com/ollama/ollama/api"
)

// IMPORTANT: Pull this model first → ollama pull bge-m3
// BGE-M3 supports 100+ languages including Bengali.
// nomic-embed-text was English-only — that's why retrieval was broken.
const EMBEDDING_MODEL = "bge-m3"

type ProductRecord struct {
	ID        int       `json:"id"`
	Content   string    `json:"content"`
	Embedding []float64 `json:"embedding"`
}

func main() {
	start := time.Now()

	rawBytes, err := os.ReadFile("Knowledge_Bank.txt")
	if err != nil {
		log.Fatalf("❌ Cannot open Knowledge_Bank.txt: %v", err)
	}

	chunks := splitByBlankLine(string(rawBytes))
	fmt.Printf("✅ %d product chunks found\n", len(chunks))
	fmt.Printf("🔍 Embedding model: %s\n", EMBEDDING_MODEL)
	fmt.Println("   (Run 'ollama pull bge-m3' if not installed)\n")

	client, err := api.ClientFromEnvironment()
	if err != nil {
		log.Fatalf("❌ Cannot connect to Ollama: %v", err)
	}

	database := make([]ProductRecord, 0, len(chunks))

	for i, chunk := range chunks {
		if i%100 == 0 {
			pct := float64(i) / float64(len(chunks)) * 100
			fmt.Printf("  [%d/%d] %.0f%% — elapsed: %s\n",
				i, len(chunks), pct, time.Since(start).Round(time.Second))
		}

		resp, err := client.Embeddings(context.Background(), &api.EmbeddingRequest{
			Model:  EMBEDDING_MODEL,
			Prompt: chunk,
		})
		if err != nil {
			log.Fatalf("❌ Embedding failed at chunk %d: %v", i, err)
		}

		database = append(database, ProductRecord{
			ID:        i,
			Content:   chunk,
			Embedding: resp.Embedding,
		})
	}

	data, _ := json.Marshal(database)
	os.WriteFile("vector_db.json", data, 0644)

	fmt.Printf("\n✅ Done! vector_db.json — %.2f MB — %d products — %s\n",
		float64(len(data))/1024/1024,
		len(database),
		time.Since(start).Round(time.Second),
	)
	fmt.Println("🚀 Now run: go run ./cmd/server")
}

func splitByBlankLine(raw string) []string {
	paragraphs := strings.Split(raw, "\n\n")
	var result []string
	for _, p := range paragraphs {
		cleaned := strings.TrimFunc(p, unicode.IsSpace)
		if cleaned != "" {
			result = append(result, cleaned)
		}
	}
	return result
}
