# DocOps

A local-first document Q&A copilot that lets you upload PDFs and CSVs, search them with two-stage vector retrieval + reranking, and get streamed answers with inline page citations—powered by an embedded MCP server and a local Ollama model.

Built to run completely on your own machine without sending documents to external LLM APIs.

---

## Architecture

DocOps is split into a thin React UI and a single FastAPI backend that hosts both the REST/SSE endpoints and a Streamable HTTP [MCP](https://modelcontextprotocol.io/) server.

```mermaid
flowchart LR
    UI["React + Vite UI<br/>(src/main.jsx)"] -->|HTTP Basic + REST / SSE| API["FastAPI Backend<br/>(main.py)"]
    API -->|In-process MCP Client| MCP["MCP Server (/mcp)<br/>(mcp_server.py)"]
    API -->|auth| SQLite[("users.sqlite3")]
    API -->|POST /api/generate| Ollama["Ollama<br/>(qwen3:4b-instruct)"]
    MCP -->|dense search| Qdrant[("Qdrant Local<br/>(qdrant_data/)")]
    MCP -->|embed + rerank| Models["SentenceTransformer +<br/>CrossEncoder"]
    MCP -->|read headers| CSV[("csv_data/&lt;user_id&gt;/")]
```

### How a question flows through the system

1. **Ingestion (`/upload/pdf`, `/upload/csv`)**
   - PDFs are read page-by-page with `pypdf`, sliced into 1,000-character chunks with 200-character overlap (preserving exact page numbers per chunk), embedded with `sentence-transformers/all-MiniLM-L6-v2`, and stored in local Qdrant tagged with `user_id` and `document_id`.
   - CSVs are validated for headers/row count and saved under `csv_data/<user_id>/`.
2. **Pre-flight tool pass (`/chat/stream`)**
   - Before asking the LLM anything, the backend opens an in-process MCP `Client(mcp)` and runs `search_docs` (top 5 hits) and `query_csv` so the model immediately knows what documents and spreadsheets exist for that user.
3. **Two-stage retrieval (`mcp_server.py`)**
   - `search_docs` embeds the query, fetches `limit * 3` dense matches from Qdrant scoped to the signed-in user, and reranks them with `cross-encoder/ms-marco-MiniLM-L6-v2`. It returns chunk IDs, filenames, and page numbers *without* raw text.
4. **Agent loop with Ollama**
   - The backend prompts Ollama (`qwen3:4b-instruct` by default) in JSON mode to either request another tool—typically `get_chunk` to pull the full text of a promising chunk—or return a final answer (up to `max_steps`, default `5`).
5. **Streaming & citations**
   - Tool status (`tool_call`, `tool_done`, `tool_error`), the answer (`token`), and matched `[1]` citation payloads (`citations`) stream over Server-Sent Events to the UI, where each citation renders as an expandable drawer showing filename, page numbers, chunk number, and source text.

---

## Setup

### Prerequisites

- **Ollama** installed and running locally with the default model pulled:
  ```bash
  ollama pull qwen3:4b-instruct
  ```
- **Docker Desktop** (for Compose), **or** **Python 3.12+** and **Node.js 20+** (for running directly on your machine).

### Option 1: Docker Compose (recommended)

1. Make sure Ollama is running on your host (`http://localhost:11434`).
2. Create a `.env` file in the repo root if you want to pass optional settings like `HF_TOKEN` (faster HuggingFace downloads) or override defaults:
   ```env
   HF_TOKEN=your_huggingface_token_optional
   ```
3. Build and start both containers:
   ```bash
   docker compose up --build
   ```
4. Open the app:
   - **Frontend:** `http://localhost:5173`
   - **Backend API & MCP endpoint:** `http://localhost:8000` (MCP at `http://localhost:8000/mcp`)

> **Notes for Docker users:**
> - `docker-compose.yml` points `OLLAMA_BASE_URL` at `http://host.docker.internal:11434` so the backend container talks to Ollama on your host (giving you host GPU acceleration on Windows/macOS).
> - Your Qdrant index (`qdrant_data/`), uploaded CSVs (`csv_data/`), and user database (`users.sqlite3`) are bind-mounted so data persists across restarts, and HuggingFace model weights are cached in the `hf_cache` volume.
> - Because Qdrant runs in embedded local mode (`qdrant_data/.lock`), stop any local `uvicorn` process before starting the Docker backend.

### Option 2: Run locally without Docker

**Backend:**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

**Frontend (in a second terminal):**
```bash
npm install
npm run dev
```
Vite serves the frontend on `http://localhost:5173`, pointing to the backend on `http://localhost:8000`.

### Configuration

`main.py` reads `.env` via `python-dotenv`. All model and runtime knobs have sensible defaults:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (`http://host.docker.internal:11434` in Compose) |
| `OLLAMA_MODEL` | `qwen3:4b-instruct` | Chat/agent model used in `/chat/stream` |
| `OLLAMA_CONTEXT_LENGTH` | `16384` | Context window (`num_ctx`) passed to Ollama |
| `DEVICE` | Auto (`cuda` if available, else `cpu`) | Device for `SentenceTransformer` and `CrossEncoder` |
| `HF_TOKEN` | *(optional)* | HuggingFace token to avoid unauthenticated download rate limits |

---

## Design Decisions

- **Metadata-first retrieval (`search_docs` → `get_chunk`) instead of stuffing chunks into the prompt:**
  `search_docs` deliberately omits chunk text and only returns chunk IDs, filenames, and page numbers. The model then calls `get_chunk` only for the chunks it actually wants to read. This keeps prompts small enough for a 4B local model (`qwen3:4b-instruct`) to stay focused and makes tool usage transparent in the UI.
- **Sharing one embedded Qdrant & model instance between FastAPI and MCP:**
  FastAPI mounts the MCP server (`mcp.streamable_http_app()`) at `/`, and `configure_retrieval()` hands the already-loaded embedder, reranker, and `QdrantClient` straight to `mcp_server.py`. That avoids loading the PyTorch models twice in RAM and prevents Qdrant's local file lock from colliding across processes—while still exposing a real authenticated `/mcp` endpoint for external MCP clients.
- **Structured JSON-mode loop over native tool calling:**
  Small local models can be inconsistent with native function-calling schemas. Driving `/api/generate` with `format: "json"` and a tiny two-action contract (`{"action": "tool", ...}` vs `{"action": "final", ...}`), plus a plain-text fallback when JSON parsing fails, turned out to be much more reliable than relying on model-specific tool-call templates. The trade-off is that `call_ollama` uses `stream=False`, so the final answer renders all at once after tool steps finish streaming.
- **Zero-infrastructure local persistence:**
  Embedded Qdrant (`qdrant_data/`), SQLite (`users.sqlite3`), and per-user folders (`csv_data/<user_id>/`) mean anyone can clone the repo and run it without provisioning Postgres, Redis, or a separate Qdrant server. The trade-off is single-process locking on `qdrant_data/` and simple SHA-256 password hashing in `users.sqlite3` that would need hardening before multi-tenant production use.
- **Strict boundaries on `query_csv`:**
  Right now `query_csv` only checks whether CSV files exist and inspects their filenames and column headers—it does not execute code or pull rows into context. Rather than letting the model guess values, the agent instruction explicitly requires it to state when row-level calculations aren't available.

---

## Results

### What's working today

- **End-to-end RAG with page-level provenance:** Upload PDFs, isolate chunks per registered user in Qdrant, rerank candidates, and click inline `[1]` citations in the UI to inspect the exact source chunk and page numbers.
- **Live agent telemetry:** Every `search_docs`, `query_csv`, and `get_chunk` step streams in real time over SSE before the answer lands.
- **Standalone MCP compatibility:** External MCP clients can connect directly to `http://localhost:8000/mcp` using the same HTTP Basic credentials.

### Retrieval Latency Benchmark (CPU vs. GPU)

Running `benchmark_device.py` directly on this project's models (`sentence-transformers/all-MiniLM-L6-v2` + `cross-encoder/ms-marco-MiniLM-L6-v2`) on a local machine with an **NVIDIA GeForce RTX 4050 Laptop GPU** after warmup:

| Operation | CPU (ms) | GPU (ms) | Speedup |
|---|---:|---:|---:|
| Embed 30 PDF chunks | 382.2 | 40.8 | ~9.4× |
| Embed 1 search query | 6.3 | 8.1 | ~0.8× |
| CrossEncoder rerank (15 pairs) | 212.4 | 25.5 | ~8.3× |
| **Total retrieval (query + rerank)** | **218.7** | **33.6** | **~6.5×** |

Single-query embedding is slightly faster on CPU due to host-to-GPU transfer overhead, while batch chunk indexing and CrossEncoder reranking are ~8–9× faster on GPU—bringing total per-question retrieval time down to **~33.6 ms**.

*(You can reproduce this on your own hardware or on a Colab/Kaggle T4 with `python benchmark_device.py`.)*

---

## What I Would Do Next

1. **Add real CSV querying (read-only DuckDB / SQL tool):** Upgrade `query_csv`—or add a `run_csv_sql` MCP tool backed by DuckDB—so the agent can run safe `SELECT` aggregations, filters, and joins across uploaded CSVs instead of only reading column names.
2. **True token-by-token answer streaming:** Switch the final Ollama turn in `/chat/stream` to `stream=True` so users see words appear immediately rather than waiting for the full completion.
3. **Production-ready auth & frontend config:** Replace raw SHA-256 password hashing in `main.py` with `argon2` or `bcrypt`, switch `API_BASE_URL` in `src/main.jsx` from hardcoded `http://localhost:8000` to `import.meta.env.VITE_API_BASE_URL` (or an Nginx `/api` proxy), and add endpoints/UI to list and delete uploaded documents.
4. **OCR fallback for scanned PDFs:** Currently `extract_pdf_chunks` rejects image-only PDFs with `422` when `pypdf` finds no extractable text; adding a lightweight OCR fallback (e.g., Tesseract or PaddleOCR) would handle scanned docs cleanly.
5. **Qdrant server mode + automated retrieval evals:** Move from local file-backed Qdrant to a `qdrant/qdrant` container in `docker-compose.yml` to support multiple backend workers, and add an evaluation suite measuring citation faithfulness and retrieval recall on sample PDFs.
