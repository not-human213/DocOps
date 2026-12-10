"""MCP tools for searching the PDF knowledge base and checking local CSV files."""

import csv
from contextvars import ContextVar
from pathlib import Path

from mcp.server import MCPServer
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer, CrossEncoder

COLLECTION_NAME = "pdf_chunks"
CSV_DIRECTORY = Path(__file__).parent / "csv_data"
auth_user_id: ContextVar[str | None] = ContextVar("auth_user_id", default=None)

mcp = MCPServer(
    "DocOps Copilot",
    instructions=(
        "Search uploaded PDF chunks with search_docs, then use get_chunk to retrieve "
        "the full text of a result. Use query_csv to check if any CSV files exist in csv_data "
        "and list their filenames and column names."
    ),
)

_embedding_model: SentenceTransformer | None = None
_qdrant: QdrantClient | None = None
_reranker: CrossEncoder | None = None


def configure_retrieval(model: SentenceTransformer, qdrant: QdrantClient, reranker: CrossEncoder) -> None:
    """Share the app's model and Qdrant client to avoid opening the local DB twice."""
    global _embedding_model, _qdrant, _reranker
    _reranker = reranker
    _embedding_model = model
    _qdrant = qdrant


def _require_retrieval() -> tuple[SentenceTransformer, QdrantClient]:
    if _embedding_model is None or _qdrant is None:
        raise RuntimeError("The PDF search tools are not ready yet.")
    return _embedding_model, _qdrant


def ranked_chunks(query: str, limit: int, document_id: str | None, user_id: str | None = None):
    """Run two-stage retrieval: dense Qdrant search followed by CrossEncoder reranking."""
    query = query.strip()
    if not query:
        raise ValueError("query cannot be blank")
    if not 1 <= limit <= 20:
        raise ValueError("limit must be between 1 and 20")

    model, qdrant = _require_retrieval()

    # Stage 1: embed the query and fetch top (limit * 3) vector matches scoped by user/document.
    vector = model.encode(query, show_progress_bar=False, normalize_embeddings=True)
    conditions = []
    if document_id:
        conditions.append(FieldCondition(key="document_id", match=MatchValue(value=document_id)))
    if user_id:
        conditions.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))
    query_filter = Filter(must=conditions) if conditions else None

    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=vector.tolist(),
        query_filter=query_filter,
        limit=limit * 3,
        with_payload=True,
    )
    hits = response.points
    if not hits:
        return []
    if _reranker is None:
        raise RuntimeError("Reranker has not been initialized.")

    # Stage 2: score each (query, chunk_text) pair with the CrossEncoder and keep the top limit.
    pairs = [(query, (hit.payload or {}).get("text", "")) for hit in hits]
    scores = _reranker.predict(pairs, batch_size=8, show_progress_bar=False)
    return sorted(zip(hits, scores), key=lambda item: item[1], reverse=True)[:limit]


def _chunk_payload(point, *, include_text: bool = True, **extra) -> dict:
    payload = point.payload or {}
    data = {
        "chunk_id": str(point.id),
        "document_id": payload.get("document_id"),
        "filename": payload.get("filename"),
        "chunk_index": payload.get("chunk_index"),
        "page_numbers": payload.get("page_numbers") or [1],
    }
    if include_text:
        data["text"] = payload.get("text", "")
    return data


@mcp.tool()
def search_docs(query: str, limit: int = 5, document_id: str | None = None, user_id: str | None = None) -> dict:
    """Check if matching PDF chunks exist and return their chunk IDs, filenames, and metadata."""
    user_id = auth_user_id.get() or user_id
    results = [
        _chunk_payload(point, include_text=False, score=point.score, rerank_score=float(score))
        for point, score in ranked_chunks(query, limit, document_id, user_id)
    ]
    return {"has_docs": bool(results), "results": results}


@mcp.tool()
def get_chunk(chunk_id: str, user_id: str | None = None) -> dict:
    """Retrieve the full text and metadata for a chunk ID from search_docs."""
    user_id = auth_user_id.get() or user_id
    _, qdrant = _require_retrieval()
    points = qdrant.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[chunk_id],
        with_payload=True,
    )
    if not points:
        raise ValueError(f"No document chunk found with ID {chunk_id!r}.")

    point = points[0]
    payload = point.payload or {}
    if user_id and payload.get("user_id") != user_id:
        raise ValueError("Chunk not found.")
    return _chunk_payload(point)


@mcp.tool()
def query_csv(user_id: str | None = None) -> dict:
    """Check if any CSV files exist in csv_data and list their filenames and column names."""
    user_id = auth_user_id.get() or user_id
    directory = CSV_DIRECTORY / user_id
    if not directory.is_dir():
        return {"has_csv_files": False, "files": []}

    files = []
    for csv_path in sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".csv"),
        key=lambda path: path.name.casefold(),
    ):
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            files.append({"filename": csv_path.name, "columns": list(reader.fieldnames or [])})

    return {"has_csv_files": bool(files), "files": files}
