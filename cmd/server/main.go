// server/main.go
// Hybrid search: BM25 (keyword) + BGE-M3 semantic, combined with RRF.
// Usage: go run ./cmd/server
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"sort"
	"strings"
	"unicode"

	"github.com/gofiber/fiber/v2"
	"github.com/gofiber/fiber/v2/middleware/logger"
	"github.com/ollama/ollama/api"
)

const (
	EMBEDDING_MODEL = "bge-m3"
	TOP_K           = 5
	PORT            = ":3000"

	// BM25 parameters
	BM25_K1 = 1.5
	BM25_B  = 0.75

	// RRF parameter — standard value, rarely needs changing
	RRF_K = 60
)

// ── Data ──────────────────────────────────────────────────────────────────────

type ProductRecord struct {
	ID        int       `json:"id"`
	Content   string    `json:"content"`
	Embedding []float64 `json:"embedding"`
}

var (
	corpus   []string        // raw product text chunks (for BM25)
	vectorDB []ProductRecord // product chunks + embeddings (for semantic)

	// BM25 index
	termDF     map[string]int
	docTF      []map[string]int
	docLengths []int
	avgDocLen  float64
)

// ── Tokenizer ─────────────────────────────────────────────────────────────────

func tokenize(text string) []string {
	var tokens []string
	var cur strings.Builder
	for _, r := range text {
		if unicode.IsSpace(r) || unicode.IsPunct(r) {
			if cur.Len() > 0 {
				tokens = append(tokens, cur.String())
				cur.Reset()
			}
		} else {
			cur.WriteRune(r)
		}
	}
	if cur.Len() > 0 {
		tokens = append(tokens, cur.String())
	}
	return tokens
}

// ── BM25 ──────────────────────────────────────────────────────────────────────

func buildBM25Index(docs []string) {
	termDF = make(map[string]int)
	docTF = make([]map[string]int, len(docs))
	docLengths = make([]int, len(docs))
	total := 0

	for i, doc := range docs {
		tokens := tokenize(doc)
		docLengths[i] = len(tokens)
		total += len(tokens)
		tf := make(map[string]int)
		for _, t := range tokens {
			tf[t]++
		}
		docTF[i] = tf
		for term := range tf {
			termDF[term]++
		}
	}
	avgDocLen = float64(total) / float64(len(docs))
}

func bm25Score(docIdx int, queryTokens []string) float64 {
	N := float64(len(corpus))
	dl := float64(docLengths[docIdx])
	score := 0.0
	for _, term := range queryTokens {
		tf := float64(docTF[docIdx][term])
		if tf == 0 {
			continue
		}
		df := float64(termDF[term])
		idf := math.Log((N-df+0.5)/(df+0.5) + 1)
		tfNorm := (tf * (BM25_K1 + 1)) / (tf + BM25_K1*(1-BM25_B+BM25_B*(dl/avgDocLen)))
		score += idf * tfNorm
	}
	return score
}

// bm25Search returns doc indices sorted by BM25 score (best first)
func bm25Search(query string) []int {
	tokens := tokenize(query)
	type scored struct {
		idx   int
		score float64
	}
	all := make([]scored, len(corpus))
	for i := range corpus {
		all[i] = scored{i, bm25Score(i, tokens)}
	}
	sort.Slice(all, func(i, j int) bool { return all[i].score > all[j].score })
	ranks := make([]int, len(all))
	for i, s := range all {
		ranks[s.idx] = i // rank[docID] = position in sorted order
	}
	return ranks
}

// ── Semantic Search ───────────────────────────────────────────────────────────

func cosineSimilarity(a, b []float64) float64 {
	var dot, normA, normB float64
	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	d := math.Sqrt(normA) * math.Sqrt(normB)
	if d == 0 {
		return 0
	}
	return dot / d
}

// semanticSearch returns doc indices sorted by cosine similarity (best first)
func semanticSearch(queryEmbedding []float64) []int {
	type scored struct {
		idx   int
		score float64
	}
	all := make([]scored, len(vectorDB))
	for i, r := range vectorDB {
		all[i] = scored{i, cosineSimilarity(queryEmbedding, r.Embedding)}
	}
	sort.Slice(all, func(i, j int) bool { return all[i].score > all[j].score })
	ranks := make([]int, len(all))
	for i, s := range all {
		ranks[s.idx] = i
	}
	return ranks
}

// ── RRF Fusion ────────────────────────────────────────────────────────────────
//
// Reciprocal Rank Fusion combines two ranked lists without needing to
// normalize scores from different scales (BM25 vs cosine similarity).
//
// For each document:   score = 1/(RRF_K + bm25_rank) + 1/(RRF_K + semantic_rank)
//
// A document ranked #1 by both methods wins. A document found by only one
// method still gets a partial boost. RRF_K=60 is the standard default.

func rrfFusion(bm25Ranks, semanticRanks []int, k int) []SearchResult {
	scores := make([]float64, len(corpus))
	for docIdx := range corpus {
		bm25Score := 1.0 / float64(RRF_K+bm25Ranks[docIdx])
		semScore := 1.0 / float64(RRF_K+semanticRanks[docIdx])
		scores[docIdx] = bm25Score + semScore
	}

	type scored struct {
		idx   int
		score float64
	}
	all := make([]scored, len(corpus))
	for i := range corpus {
		all[i] = scored{i, scores[i]}
	}
	sort.Slice(all, func(i, j int) bool { return all[i].score > all[j].score })

	if k > len(all) {
		k = len(all)
	}
	results := make([]SearchResult, k)
	for i := 0; i < k; i++ {
		results[i] = SearchResult{
			Rank:     i + 1,
			RRFScore: math.Round(all[i].score*100000) / 100000,
			Content:  corpus[all[i].idx],
		}
	}
	return results
}

// ── Response types ────────────────────────────────────────────────────────────

type SearchResult struct {
	Rank     int     `json:"rank"`
	RRFScore float64 `json:"rrf_score"`
	Content  string  `json:"content"`
}

type SearchResponse struct {
	Query   string         `json:"query"`
	Mode    string         `json:"mode"` // "hybrid", "bm25_only"
	Results []SearchResult `json:"results"`
}

// ── Loaders ───────────────────────────────────────────────────────────────────

func loadCorpus(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	var cur strings.Builder
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)

	for scanner.Scan() {
		line := scanner.Text()
		if strings.TrimSpace(line) == "" {
			if cur.Len() > 0 {
				corpus = append(corpus, strings.TrimSpace(cur.String()))
				cur.Reset()
			}
		} else {
			cur.WriteString(line + "\n")
		}
	}
	if cur.Len() > 0 {
		corpus = append(corpus, strings.TrimSpace(cur.String()))
	}
	return scanner.Err()
}

func loadVectorDB(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, &vectorDB)
}

// ── Main ──────────────────────────────────────────────────────────────────────

func main() {
	// Load corpus for BM25
	fmt.Println("📦 Loading Knowledge_Bank.txt...")
	if err := loadCorpus("Knowledge_Bank.txt"); err != nil {
		log.Fatalf("❌ %v", err)
	}
	fmt.Printf("✅ %d products loaded\n", len(corpus))

	// Build BM25 index
	fmt.Println("🔨 Building BM25 index...")
	buildBM25Index(corpus)
	fmt.Printf("✅ BM25 ready — %d unique terms\n", len(termDF))

	// Load vector DB for semantic search (optional)
	semanticReady := false
	fmt.Println("📦 Loading vector_db.json...")
	if err := loadVectorDB("vector_db.json"); err != nil {
		fmt.Println("⚠️  vector_db.json not found — running BM25-only mode")
		fmt.Println("   Run indexer to enable hybrid search: go run ./cmd/indexer")
	} else {
		fmt.Printf("✅ %d embeddings loaded — hybrid mode active\n", len(vectorDB))
		semanticReady = true
	}

	// Connect to Ollama (only needed for embedding queries in hybrid mode)
	var ollamaClient *api.Client
	if semanticReady {
		client, err := api.ClientFromEnvironment()
		if err != nil {
			fmt.Println("⚠️  Cannot connect to Ollama — falling back to BM25-only")
			semanticReady = false
		} else {
			ollamaClient = client
		}
	}

	app := fiber.New()
	app.Use(logger.New())

	app.Post("/search", func(c *fiber.Ctx) error {
		query := strings.TrimSpace(c.FormValue("query"))
		if query == "" {
			var body map[string]string
			c.BodyParser(&body)
			query = strings.TrimSpace(body["query"])
		}
		if query == "" {
			return c.Status(400).JSON(fiber.Map{"error": "query is required"})
		}

		// ── BM25 ranking ──────────────────────────────────────────────────
		bm25Ranks := bm25Search(query)

		// ── Semantic ranking (if available) ───────────────────────────────
		if !semanticReady {
			// BM25 only — still return useful results
			results := bm25OnlyResults(bm25Ranks, TOP_K)
			return c.JSON(SearchResponse{Query: query, Mode: "bm25_only", Results: results})
		}

		embResp, err := ollamaClient.Embeddings(context.Background(), &api.EmbeddingRequest{
			Model:  EMBEDDING_MODEL,
			Prompt: query,
		})
		if err != nil {
			// Graceful fallback to BM25 if Ollama hiccups
			results := bm25OnlyResults(bm25Ranks, TOP_K)
			return c.JSON(SearchResponse{Query: query, Mode: "bm25_only", Results: results})
		}

		semanticRanks := semanticSearch(embResp.Embedding)

		// ── RRF fusion ────────────────────────────────────────────────────
		results := rrfFusion(bm25Ranks, semanticRanks, TOP_K)
		return c.JSON(SearchResponse{Query: query, Mode: "hybrid", Results: results})
	})

	app.Get("/stats", func(c *fiber.Ctx) error {
		return c.JSON(fiber.Map{
			"products":        len(corpus),
			"unique_terms":    len(termDF),
			"semantic_ready":  semanticReady,
			"embedding_model": EMBEDDING_MODEL,
		})
	})

	fmt.Printf("\n🚀 Hybrid search on http://localhost%s\n", PORT)
	fmt.Println(`   curl -X POST http://localhost:3000/search -d '{"query":"গরমে পরার জন্য কী কিনব?"}'`)
	log.Fatal(app.Listen(PORT))
}

// bm25OnlyResults converts BM25 rank array to SearchResult slice
func bm25OnlyResults(ranks []int, k int) []SearchResult {
	type idxRank struct {
		idx  int
		rank int
	}
	all := make([]idxRank, len(corpus))
	for i, r := range ranks {
		all[i] = idxRank{i, r}
	}
	sort.Slice(all, func(i, j int) bool { return all[i].rank < all[j].rank })
	if k > len(all) {
		k = len(all)
	}
	results := make([]SearchResult, k)
	for i := 0; i < k; i++ {
		results[i] = SearchResult{
			Rank:    i + 1,
			Content: corpus[all[i].idx],
		}
	}
	return results
}
