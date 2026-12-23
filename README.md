# PolicyLens

Cited question answering over insurance policy documents. Upload policies as PDF or text, ask a question in plain language, and get an answer where every statement links back to the page and section it came from.

Everything runs locally and for free: open embedding models, FAISS, and an LLM served by [Ollama](https://ollama.com). No API keys.

## How it works

```
PDF / text ──> parse pages ──> section-aware chunks ──┬─> BM25 inverted index
                                                      └─> MiniLM embeddings ─> FAISS

question ──> agent (tool calling)
               ├─ search_policy ──> BM25 + vector ──> rank fusion ──> cross-encoder rerank
               ├─ list_documents
               └─ get_document_metadata
             ──> answer with [n] citations ──> only cited passages returned as sources
```

- **Section-aware chunking.** Chunks never cross a section heading and carry their page number and section title. The document name and section are prepended before indexing, so a chunk about "Flood" under "Exclusions" is retrievable as an exclusion.
- **Hybrid retrieval.** BM25 catches exact terms (form numbers, dollar limits, defined terms); dense vectors catch paraphrases. The two rankings are merged with reciprocal rank fusion, then a cross-encoder reranks the top candidates.
- **Agentic tool use.** The LLM decides which tools to call and in what order: it can list documents, inspect metadata, and run several searches before answering. If it tries to answer without retrieving anything, the agent runs a search for it and asks again.
- **Grounding check.** Each retrieved passage gets a number. The answer must cite those numbers; citations to passages that were never retrieved are dropped, and an answer with no valid citation is returned with `grounded: false` so the UI can flag it for review.

## Quick start

Requires Python 3.10+ and Ollama.

```bash
ollama pull llama3.1            # any Ollama model with tool support works

pip install -r requirements.txt
uvicorn app.main:create_app --factory --port 8000
```

Open http://localhost:8000 and upload one of the fictional sample policies:

- `sample_docs/auto_policy.pdf` (4 pages): try *"What is the collision deductible?"*, *"Am I covered while driving for a ride-sharing service?"* or *"Does coverage apply in Mexico?"*
- `sample_docs/homeowners_policy.txt` (3 pages): try *"Is water damage from a burst pipe covered?"* or *"What deductible applies to hail damage?"*

The embedding and reranking models (about 170 MB in total) download on first use.

### Hosted LLM instead of Ollama (Groq)

For machines that cannot run a local model, such as a small cloud host, PolicyLens can call [Groq](https://console.groq.com)'s OpenAI-compatible API, which has a free tier. Retrieval still runs locally; only the retrieved passages and the question are sent to Groq.

```bash
export GROQ_API_KEY=gsk_...      # PowerShell: $env:GROQ_API_KEY = "gsk_..."
uvicorn app.main:create_app --factory --port 8000
```

Setting `GROQ_API_KEY` switches the provider to Groq. Any other OpenAI-compatible endpoint works by also setting `POLICYLENS_LLM_API_URL`.

### Docker

```bash
docker compose up --build
docker compose exec ollama ollama pull llama3.1
```

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/documents` | Upload and index a `.pdf`, `.txt` or `.md` file (multipart field `file`) |
| `GET` | `/documents` | List indexed documents |
| `GET` | `/documents/{id}` | Metadata for one document: pages, chunks, sections |
| `DELETE` | `/documents/{id}` | Remove a document from the index |
| `POST` | `/search` | Hybrid search without the LLM: `{"query": "...", "k": 5, "doc_id": null}` |
| `POST` | `/ask` | Agent answer with citations: `{"question": "...", "doc_id": null}` |
| `GET` | `/health` | Document and chunk counts |

Interactive docs are at `/docs`.

Example `/ask` response:

```json
{
  "answer": "Sudden and accidental water damage from a burst pipe is covered, but not the cost of repairing the pipe itself [1].",
  "sources": [
    {"n": 1, "doc_name": "homeowners_policy.txt", "page": 1, "section": "SECTION 2 - COVERED PERILS", "text": "...", "score": 7.42}
  ],
  "grounded": true,
  "retrieved": 5,
  "steps": [{"tool": "search_policy", "args": {"query": "burst pipe water damage coverage"}}]
}
```

## Configuration

Set through environment variables.

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `POLICYLENS_LLM_MODEL` | `llama3.1` (Ollama), `openai/gpt-oss-120b` (Groq) | Chat model (must support tools) |
| `GROQ_API_KEY` | unset | API key for the hosted provider; setting it selects Groq |
| `POLICYLENS_LLM_PROVIDER` | `ollama`, or `groq` when a key is set | Force a provider |
| `POLICYLENS_LLM_API_URL` | `https://api.groq.com/openai/v1` | Base URL of the OpenAI-compatible API |
| `POLICYLENS_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `POLICYLENS_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker; set empty to disable |
| `POLICYLENS_EMBED_BACKEND` | `st` | `hash` uses a model-free hashing embedder (tests, CI) |
| `POLICYLENS_DATA_DIR` | `data` | Where uploads, chunks and vectors are stored |
| `POLICYLENS_CHUNK_WORDS` / `_CHUNK_OVERLAP` | `180` / `40` | Chunk window size and overlap, in words |
| `POLICYLENS_CANDIDATES` | `30` | Candidates taken from each retriever before fusion |
| `POLICYLENS_MAX_AGENT_STEPS` | `4` | Maximum LLM turns per question |

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The test suite uses the hashing embedder and a scripted LLM, so it needs no model downloads and no running Ollama.

## Project layout

```
app/
  ingest.py   parsing and section-aware chunking
  index.py    BM25, embeddings, FAISS, rank fusion, reranking, persistence
  agent.py    tool-calling loop and citation check
  llm.py      Ollama client
  main.py     FastAPI routes
  static/     single-page UI
sample_docs/  fictional homeowners policy for trying it out
tests/
```

## Limitations

- The FAISS index is a flat (exact) index held in memory. That is fine for thousands of pages; a larger corpus would want an IVF or HNSW index.
- Scanned PDFs need OCR first; only embedded text is extracted.
- The citation check confirms that cited passages were retrieved. It does not verify that each sentence is entailed by its citation, so answers still need analyst review.
- There is no authentication. Run it on a trusted network.

## License

MIT
