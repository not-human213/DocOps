# DocOps

A document Q&A copilot that lets you upload PDFs and CSVs, search them with two-stage vector retrieval + reranking, and get streamed answers with inline page citations—powered by an embedded MCP server and a Google Gemini for answer generation.

Embeddings, retrieval and storage run locally. Questions and retrieved excerpts are sent to the Gemini API for generation. Review document sensitivity and Google API data terms before use.

---

## Architecture

DocOps is split into a thin React UI and a single FastAPI backend that hosts both the REST/SSE endpoints and a Streamable HTTP [MCP](https://modelcontextprotocol.io/) server.

```mermaid
flowchart LR
    UI["React + Vite UI<br/>(src/main.jsx)"] -->|Bearer + REST / SSE| API["FastAPI Backend<br/>(main.py)"]
    API -->|In-process MCP Client| MCP["MCP Server (/mcp)<br/>(mcp_server.py)"]
    API -->|auth| SQLite[("users.sqlite3")]
    API -->|generateContent| Gemini["Google Gemini"]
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
   - `search_docs` embeds the query, fetches `limit * 3` dense matches from Qdrant scoped to the signed-in user, reranks them with `cross-encoder/ms-marco-MiniLM-L6-v2`, and removes exact duplicate chunk text. The chat pre-flight requests the top 5 results with their text so the model can use multiple chunks in one answer; standalone MCP searches omit text by default.
4. **Agent loop with Gemini**
   - The backend prompts Gemini in JSON mode to answer from the retrieved chunk text or request another tool, such as `get_chunk` for an additional chunk (up to `max_steps`, default `5`).
5. **Streaming & citations**
   - Tool status (`tool_call`, `tool_done`, `tool_error`), the answer (`token`), and matched `[1]` citation payloads (`citations`) stream over Server-Sent Events to the UI, where each citation renders as an expandable drawer showing filename, page numbers, chunk number, and source text.

---

## Setup

### Prerequisites

- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
- **Docker Desktop** (Compose 2.24+ and Python for the file setup step), **or** **Python 3.12+** and **Node.js 20+** (for running directly on your machine).

### Option 1: Docker Compose (recommended)

1. Obtain a Gemini API key from Google AI Studio.
2. Copy `.env.example` to `.env` and set your key locally:
   ```env
   GEMINI_API_KEY=your_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
3. On a fresh clone, create the SQLite file before Compose binds it. This command preserves an existing database.
   ```bash
   python -c "from pathlib import Path; Path('users.sqlite3').touch(exist_ok=True)"
   ```
4. Build and start both containers:
   ```bash
   docker compose up --build
   ```
5. Open the app:
   - **Frontend:** `http://localhost:5173`
   - **Backend API & MCP endpoint:** `http://localhost:8000` (MCP at `http://localhost:8000/mcp`)

> **Notes for Docker users:**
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
Vite serves the frontend on `http://localhost:5173`. Set `VITE_API_BASE_URL` before starting Vite to override the default API URL of `http://localhost:8000`.

### Accounts and sessions

- Register with a 3–80 character username and a 12–200 character password. Usernames are case-insensitive and cannot contain a colon.
- DocOps stores Argon2id password hashes. A successful password login upgrades an older SHA-256 hash in place and preserves the account ID and documents. Existing passwords still work.
- `POST /auth/register` and `POST /auth/login` return an eight-hour bearer token. The browser keeps it in tab session storage. SQLite stores its digest. `POST /auth/logout` revokes the supplied token. Closing the tab alone leaves the server session valid until expiry.
- The API and MCP also accept HTTP Basic for existing clients. Compose publishes both services on loopback. Keep this setup local.
- Run `python -m unittest discover -s tests -v` to exercise authentication with temporary databases. Local databases, uploads, indexes and environment files are ignored by Git.

### Configuration

`main.py` reads `.env` via `python-dotenv`. All model and runtime knobs have sensible defaults:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Required | Server-side Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model for agent and answer generation |
| `DEVICE` | Auto (`cuda` if available, else `cpu`) | Device for `SentenceTransformer` and `CrossEncoder` |
| `HF_TOKEN` | *(optional)* | HuggingFace token to avoid unauthenticated download rate limits |

---

## Design Decisions

- **Bounded multi-chunk retrieval:**
  Chat searches include the text of the top 5 reranked chunks, giving the model multiple relevant passages to work from without relying on it to make separate `get_chunk` calls. Standalone MCP searches remain metadata-only by default and can request text with `include_text`; `get_chunk` remains available for follow-up retrieval.
- **Sharing one embedded Qdrant & model instance between FastAPI and MCP:**
  FastAPI mounts the MCP server (`mcp.streamable_http_app()`) at `/`, and `configure_retrieval()` hands the already-loaded embedder, reranker, and `QdrantClient` straight to `mcp_server.py`. That avoids loading the PyTorch models twice in RAM and prevents Qdrant's local file lock from colliding across processes—while still exposing a real authenticated `/mcp` endpoint for external MCP clients.
- **Structured JSON-mode loop over native tool calling:**
  Small local models can be inconsistent with native function-calling schemas. Using Gemini with `responseMimeType: "application/json"` and a tiny two-action contract (`{"action": "tool", ...}` vs `{"action": "final", ...}`), plus a plain-text fallback when JSON parsing fails, turned out to be much more reliable than relying on model-specific tool-call templates. The final answer currently renders all at once after tool steps finish streaming.
- **Local persistence:**
  Embedded Qdrant (`qdrant_data/`), SQLite (`users.sqlite3`), and per-user folders (`csv_data/<user_id>/`) mean anyone can clone the repo and run it without provisioning Postgres, Redis, or a separate Qdrant server. Embedded Qdrant permits one process at a time to access the index.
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

---

## What I Would Do Next

1. **Add real CSV querying (read-only DuckDB / SQL tool):** Upgrade `query_csv`—or add a `run_csv_sql` MCP tool backed by DuckDB—so the agent can run safe `SELECT` aggregations, filters, and joins across uploaded CSVs instead of only reading column names.
2. **True token-by-token answer streaming:** Use Gemini streaming generation for the final answer.
3. **Document management:** Add endpoints and a UI to list and delete uploaded documents.
4. **OCR fallback for scanned PDFs:** Currently `extract_pdf_chunks` rejects image-only PDFs with `422` when `pypdf` finds no extractable text; adding a lightweight OCR fallback (e.g., Tesseract or PaddleOCR) would handle scanned docs cleanly.
5. **Qdrant server mode + automated retrieval evals:** Move from local file-backed Qdrant to a `qdrant/qdrant` container in `docker-compose.yml` to support multiple backend workers, and add an evaluation suite measuring citation faithfulness and retrieval recall on sample PDFs.

## Vercel deployment

See [DEPLOY_VERCEL.md](DEPLOY_VERCEL.md) for the single-project cloud setup and its limitations.
