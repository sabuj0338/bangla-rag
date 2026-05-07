// server/main.go
// Hybrid search (BM25 + BGE-M3) + Groq answer generation.
// Usage: GROQ_API_KEY=your_key go run ./cmd/server
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"unicode"

	"github.com/gofiber/fiber/v2"
	"github.com/gofiber/fiber/v2/middleware/logger"
	"github.com/ollama/ollama/api"
)

const (
	EMBEDDING_MODEL = "bge-m3"
	GROQ_MODEL      = "llama-3.1-8b-instant" // fastest Groq model
	GROQ_API_URL    = "https://api.groq.com/openai/v1/chat/completions"
	TOP_K           = 5
	PORT            = ":3000"
	BM25_K1         = 1.5
	BM25_B          = 0.75
	RRF_K           = 60

	// If top BM25 score exceeds this, skip embedding — exact match found
	BM25_CONFIDENCE_THRESHOLD = 15.0
)

// ── Embedding cache ───────────────────────────────────────────────────────────
// Reduces repeated query latency from ~150ms → ~0ms

type EmbeddingCache struct {
	mu    sync.RWMutex
	store map[string][]float64
}

func (c *EmbeddingCache) Get(query string) ([]float64, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	v, ok := c.store[query]
	return v, ok
}

func (c *EmbeddingCache) Set(query string, embedding []float64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.store[query] = embedding
}

var embCache = &EmbeddingCache{store: make(map[string][]float64)}

// ── Data ──────────────────────────────────────────────────────────────────────

type ProductRecord struct {
	ID        int       `json:"id"`
	Content   string    `json:"content"`
	Embedding []float64 `json:"embedding"`
}

var (
	corpus     []string
	vectorDB   []ProductRecord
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

type rankedDoc struct {
	idx   int
	score float64
}

func bm25Search(query string) ([]int, float64) {
	tokens := tokenize(query)
	all := make([]rankedDoc, len(corpus))
	for i := range corpus {
		all[i] = rankedDoc{i, bm25Score(i, tokens)}
	}
	sort.Slice(all, func(i, j int) bool { return all[i].score > all[j].score })

	topScore := all[0].score
	ranks := make([]int, len(corpus))
	for i, s := range all {
		ranks[s.idx] = i
	}
	return ranks, topScore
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

func semanticSearch(queryEmbedding []float64) []int {
	all := make([]rankedDoc, len(vectorDB))
	for i, r := range vectorDB {
		all[i] = rankedDoc{i, cosineSimilarity(queryEmbedding, r.Embedding)}
	}
	sort.Slice(all, func(i, j int) bool { return all[i].score > all[j].score })
	ranks := make([]int, len(vectorDB))
	for i, s := range all {
		ranks[s.idx] = i
	}
	return ranks
}

// ── RRF ───────────────────────────────────────────────────────────────────────

func rrfFusion(bm25Ranks, semanticRanks []int, k int) []string {
	scores := make([]float64, len(corpus))
	for i := range corpus {
		scores[i] = 1.0/float64(RRF_K+bm25Ranks[i]) +
			1.0/float64(RRF_K+semanticRanks[i])
	}
	all := make([]rankedDoc, len(corpus))
	for i := range corpus {
		all[i] = rankedDoc{i, scores[i]}
	}
	sort.Slice(all, func(i, j int) bool { return all[i].score > all[j].score })
	if k > len(all) {
		k = len(all)
	}
	result := make([]string, k)
	for i := 0; i < k; i++ {
		result[i] = corpus[all[i].idx]
	}
	return result
}

func bm25TopK(ranks []int, k int) []string {
	type ir struct{ idx, rank int }
	all := make([]ir, len(corpus))
	for i, r := range ranks {
		all[i] = ir{i, r}
	}
	sort.Slice(all, func(i, j int) bool { return all[i].rank < all[j].rank })
	if k > len(all) {
		k = len(all)
	}
	result := make([]string, k)
	for i := 0; i < k; i++ {
		result[i] = corpus[all[i].idx]
	}
	return result
}

// ── Groq API ──────────────────────────────────────────────────────────────────

type groqMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type groqRequest struct {
	Model       string        `json:"model"`
	Messages    []groqMessage `json:"messages"`
	MaxTokens   int           `json:"max_tokens"`
	Temperature float64       `json:"temperature"`
}

type groqResponse struct {
	Choices []struct {
		Message groqMessage `json:"message"`
	} `json:"choices"`
}

func callGroq(apiKey, query string, chunks []string) (string, error) {
	// Build context from retrieved chunks
	var ctx strings.Builder
	for i, chunk := range chunks {
		ctx.WriteString(fmt.Sprintf("[পণ্য %d]\n%s\n\n", i+1, chunk))
	}

	systemPrompt := `তুমি একজন বাংলাদেশি ই-কমার্স বিক্রয় প্রতিনিধি। 
নিচের পণ্যের তথ্য ব্যবহার করে গ্রাহকের প্রশ্নের উত্তর দাও।
শুধুমাত্র প্রদত্ত তথ্যের উপর ভিত্তি করে সংক্ষিপ্ত ও সহায়ক উত্তর দাও।
তথ্য না থাকলে বিনয়ের সাথে জানাও।`

	userPrompt := fmt.Sprintf("পণ্যের তথ্য:\n%s\nপ্রশ্ন: %s", ctx.String(), query)

	body, _ := json.Marshal(groqRequest{
		Model: GROQ_MODEL,
		Messages: []groqMessage{
			{Role: "system", Content: systemPrompt},
			{Role: "user", Content: userPrompt},
		},
		MaxTokens:   300,
		Temperature: 0.3,
	})

	req, _ := http.NewRequest("POST", GROQ_API_URL, bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+apiKey)
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	respBody, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 {
		return "", fmt.Errorf("groq error %d: %s", resp.StatusCode, string(respBody))
	}

	var groqResp groqResponse
	json.Unmarshal(respBody, &groqResp)
	if len(groqResp.Choices) == 0 {
		return "", fmt.Errorf("empty response from Groq")
	}
	return groqResp.Choices[0].Message.Content, nil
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

// ── Main ──────────────────────────────────────────────────────────────────────

func main() {
	groqAPIKey := os.Getenv("GROQ_API_KEY")
	if groqAPIKey == "" {
		log.Fatal("❌ GROQ_API_KEY environment variable not set\n" +
			"   Get a free key at https://console.groq.com\n" +
			"   Run: GROQ_API_KEY=your_key go run ./cmd/server")
	}

	fmt.Println("📦 Loading Knowledge_Bank.txt...")
	if err := loadCorpus("Knowledge_Bank.txt"); err != nil {
		log.Fatalf("❌ %v", err)
	}

	fmt.Println("🔨 Building BM25 index...")
	buildBM25Index(corpus)
	fmt.Printf("✅ %d products, %d unique terms\n", len(corpus), len(termDF))

	semanticReady := false
	fmt.Println("📦 Loading vector_db.json...")
	data, err := os.ReadFile("vector_db.json")
	if err == nil {
		if json.Unmarshal(data, &vectorDB) == nil {
			semanticReady = true
			fmt.Printf("✅ %d embeddings loaded — hybrid mode active\n", len(vectorDB))
		}
	} else {
		fmt.Println("⚠️  No vector_db.json — BM25-only mode")
	}

	var ollamaClient *api.Client
	if semanticReady {
		if c, err := api.ClientFromEnvironment(); err == nil {
			ollamaClient = c
		} else {
			fmt.Println("⚠️  Ollama not available — BM25-only mode")
			semanticReady = false
		}
	}

	app := fiber.New()
	app.Use(logger.New())

	// /search — retrieval only (for debugging)
	app.Post("/search", func(c *fiber.Ctx) error {
		query := extractQuery(c)
		if query == "" {
			return c.Status(400).JSON(fiber.Map{"error": "query is required"})
		}
		chunks, mode := retrieve(query, semanticReady, ollamaClient)
		return c.JSON(fiber.Map{"query": query, "mode": mode, "results": chunks})
	})

	// /ask — retrieval + Groq answer
	app.Post("/ask", func(c *fiber.Ctx) error {
		query := extractQuery(c)
		if query == "" {
			return c.Status(400).JSON(fiber.Map{"error": "query is required"})
		}

		chunks, mode := retrieve(query, semanticReady, ollamaClient)
		answer, err := callGroq(groqAPIKey, query, chunks)
		if err != nil {
			return c.Status(500).JSON(fiber.Map{"error": err.Error()})
		}

		return c.JSON(fiber.Map{
			"query":  query,
			"mode":   mode,
			"answer": answer,
		})
	})

	fmt.Printf("\n🚀 Server on http://localhost%s\n", PORT)
	fmt.Println(`   curl -X POST http://localhost:3000/ask -d '{"query":"জৈব সার এর দাম কত?"}'`)
	log.Fatal(app.Listen(PORT))
}

// retrieve runs hybrid or BM25-only search and returns top chunks + mode label.
// Implements two latency optimizations:
//  1. Embedding cache — repeated queries skip the Ollama call
//  2. BM25 confidence bypass — exact matches skip embedding entirely
func retrieve(query string, semanticReady bool, ollamaClient *api.Client) ([]string, string) {
	bm25Ranks, topBM25Score := bm25Search(query)

	if !semanticReady || ollamaClient == nil {
		return bm25TopK(bm25Ranks, TOP_K), "bm25_only"
	}

	// Optimization 2: skip embedding if BM25 already has a strong exact match
	if topBM25Score >= BM25_CONFIDENCE_THRESHOLD {
		return bm25TopK(bm25Ranks, TOP_K), "bm25_confident"
	}

	// Optimization 1: reuse cached embedding for repeated queries
	embedding, cached := embCache.Get(query)
	if !cached {
		resp, err := ollamaClient.Embeddings(context.Background(), &api.EmbeddingRequest{
			Model:  EMBEDDING_MODEL,
			Prompt: query,
		})
		if err != nil {
			// Graceful fallback
			return bm25TopK(bm25Ranks, TOP_K), "bm25_only"
		}
		embedding = resp.Embedding
		embCache.Set(query, embedding)
	}

	semanticRanks := semanticSearch(embedding)
	mode := "hybrid"
	if cached {
		mode = "hybrid_cached"
	}
	return rrfFusion(bm25Ranks, semanticRanks, TOP_K), mode
}

func extractQuery(c *fiber.Ctx) string {
	q := strings.TrimSpace(c.FormValue("query"))
	if q == "" {
		var body map[string]string
		c.BodyParser(&body)
		q = strings.TrimSpace(body["query"])
	}
	return q
}
