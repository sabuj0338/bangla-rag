# Bangla Sales RAG — Go + Ollama

A high-performance Bangla sales representative RAG system built with Go Fiber and local Ollama models.

## Architecture

```
User Query (Bangla)
      │
      ▼
[Embed query]           ← nomic-embed-text (Ollama)
      │
      ▼
[RAM Search]            ← Cosine similarity over 5000 products (~1ms)
      │
      ▼
[Top-3 Chunks]
      │
      ▼
[Build Prompt]          ← Inject product context + Bangla system instructions
      │
      ▼
[Generate Answer]       ← qwen3:4b (Ollama)
      │
      ▼
JSON Response
```

## Setup

### 1. Prerequisites

- Go 1.22+
- Ollama running locally (`ollama serve`)

### 2. Pull the required models

```bash
# Dedicated embedding model (smaller, faster, better for search than qwen3:4b)
ollama pull nomic-embed-text

# Chat model (you already have this)
# ollama pull qwen3:4b
```

### 3. Place your data file

Copy `Knowledge_Bank.txt` into this folder (same directory as go.mod).

### 4. Install Go dependencies

```bash
go mod tidy
```

### 5. Build the vector index (run once)

```bash
go run ./cmd/indexer
```

This reads `Knowledge_Bank.txt`, generates embeddings for all 5000 products,
and saves them to `vector_db.json`. Takes a few minutes on first run.

### 6. Start the server

```bash
go run ./cmd/server
```

---

## API Usage

### POST /ask

**JSON body:**
```bash
curl -X POST http://localhost:3000/ask \
     -H "Content-Type: application/json" \
     -d '{"query":"জৈব সার এর দাম কত?"}'
```

**Form value:**
```bash
curl -X POST http://localhost:3000/ask \
     -d "query=ফাস্ট চার্জার কিনতে চাই"
```

**Response:**
```json
{
  "answer": "জৈব সার এর মূল্য ৩৭০৯ টাকা। এই পণ্যে এসিআই ওয়ারেন্টি রয়েছে...",
  "top_chunks": ["জৈব সার। মাটির উর্বরতা বাড়ায়..."],
  "scores": [0.94, 0.87, 0.81],
  "latency_ms": 850,
  "retrieval_ms": 1
}
```

### GET /health

```bash
curl http://localhost:3000/health
```

---

## Performance Notes

| Step                | Typical Time  |
|---------------------|---------------|
| RAM vector search   | ~1 ms         |
| Embedding (query)   | ~50–150 ms    |
| LLM generation      | ~500–2000 ms  |
| **Total**           | **~600–2200 ms** |

The bottleneck is the LLM generation on a laptop GPU/CPU.
For true <100ms, you'd need Groq API with a hosted model.
The retrieval pipeline itself (embed + search) is already near-instant.

---

## Why nomic-embed-text instead of qwen3:4b for embeddings?

`qwen3:4b` is a *generative* model — it's tuned to write text, not to produce mathematically consistent similarity vectors. `nomic-embed-text` is specifically trained for semantic search: its vector space is optimized so that similar meanings cluster together. Using it will give significantly more accurate retrieval results for your Bangla product queries.