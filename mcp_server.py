"""MCP tools for searching the PDF knowledge base and querying local CSV files."""

import csv
from collections import Counter
from math import isfinite
from pathlib import Path

from mcp.server import MCPServer
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer, CrossEncoder

COLLECTION_NAME = "pdf_chunks"
CSV_DIRECTORY = Path(__file__).parent / "csv_data"
CSV_DIRECTORY.mkdir(exist_ok=True)

mcp = MCPServer(
    "DocOps Copilot",
    instructions=(
        "Search uploaded PDF chunks with search_docs, then use get_chunk to retrieve "
        "the full text of a result. Use query_csv to find rows in CSV files placed in csv_data."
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
    query = query.strip()
    if not query:
        raise ValueError("query cannot be blank")
    if not 1 <= limit <= 20:
        raise ValueError("limit must be between 1 and 20")

    model, qdrant = _require_retrieval()
    vector = model.encode(query, show_progress_bar=False, normalize_embeddings=True)
    query_filter = None
    conditions = []
    if document_id:
        conditions.append(FieldCondition(key="document_id", match=MatchValue(value=document_id)))
    if user_id:
        conditions.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))
    if conditions:
        query_filter = Filter(must=conditions)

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
    pairs = [(query, (hit.payload or {}).get("text", "")) for hit in hits]
    scores = _reranker.predict(pairs, batch_size=8, show_progress_bar=False)
    return sorted(zip(hits, scores), key=lambda item: item[1], reverse=True)[:limit]


@mcp.tool()
def search_docs(query: str, limit: int = 5, document_id: str | None = None, user_id: str | None = None) -> dict:
    """Find the most relevant uploaded PDF chunks for a question or search phrase."""
    return {
        "results": [
            {
                "chunk_id": str(point.id),
                "score": point.score,
                "rerank_score": float(score),
                "document_id": (point.payload or {}).get("document_id"),
                "filename": (point.payload or {}).get("filename"),
                "chunk_index": (point.payload or {}).get("chunk_index"),
                "page_numbers": (point.payload or {}).get("page_numbers") or [1],
                "text": (point.payload or {}).get("text", ""),
            }
            for point, score in ranked_chunks(query, limit, document_id, user_id)
        ]
    }


@mcp.tool()
def get_chunk(chunk_id: str, user_id: str | None = None) -> dict:
    """Retrieve the full text and metadata for a chunk ID from search_docs."""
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
    return {
        "chunk_id": str(point.id),
        "document_id": payload.get("document_id"),
        "filename": payload.get("filename"),
        "chunk_index": payload.get("chunk_index"),
        "page_numbers": payload.get("page_numbers") or [1],
        "text": payload.get("text", ""),
    }


@mcp.tool()
def list_csv_files(user_id: str | None = None) -> dict:
    """List CSV files available to the agent and their header columns."""
    directory = CSV_DIRECTORY / user_id if user_id else CSV_DIRECTORY
    if not directory.is_dir():
        return {"files": []}
    files = []
    for csv_path in sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".csv"),
        key=lambda path: path.name.casefold(),
    ):
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            files.append({"filename": csv_path.name, "columns": reader.fieldnames or []})
    return {"files": files}


@mcp.tool()
def summarize_csv(csv_file: str, user_id: str | None = None) -> dict:
    """Scan CSV rows for numeric ranges, common values and missing data."""
    directory = CSV_DIRECTORY / user_id if user_id else CSV_DIRECTORY
    path = (directory / csv_file).resolve()
    if path.parent != directory.resolve() or path.suffix.lower() != ".csv":
        raise ValueError("Choose a CSV from list_csv_files.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        filled = Counter()
        numeric = Counter()
        lowest, highest = {}, {}
        # Drop high-cardinality columns from frequency counts (URLs, review text).
        counts = {column: Counter() for column in columns}
        rows = 0
        for row in reader:
            rows += 1
            for column in columns:
                value = (row.get(column) or "").strip()
                if not value:
                    continue
                filled[column] += 1
                if column in counts:
                    counts[column][value] += 1
                    if len(counts[column]) > 100 or len(value) > 120:
                        del counts[column]
                try:
                    number = float(value)
                except ValueError:
                    continue
                if isfinite(number):
                    numeric[column] += 1
                    lowest[column] = min(lowest.get(column, number), number)
                    highest[column] = max(highest.get(column, number), number)
    summary = {}
    for column in columns:
        stats = {"missing": rows - filled[column]}
        if column in counts:
            stats["most_common"] = dict(counts[column].most_common(5))
        if filled[column] and numeric[column] == filled[column]:
            stats.update(minimum=lowest[column], maximum=highest[column])
        summary[column] = stats
    return {"filename": csv_file, "rows": rows, "columns": summary}


@mcp.tool()
def query_csv(csv_file: str, column: str, value: str, limit: int = 20, user_id: str | None = None) -> dict:
    """Return CSV rows in csv_data whose selected column contains the given value."""
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    if Path(csv_file).name != csv_file or not csv_file.lower().endswith(".csv"):
        raise ValueError("csv_file must be the name of a .csv file in the csv_data folder")

    directory = CSV_DIRECTORY / user_id if user_id else CSV_DIRECTORY
    csv_path = (directory / csv_file).resolve()
    if csv_path.parent != directory.resolve():
        raise ValueError("CSV files must be inside the csv_data folder")
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found in {CSV_DIRECTORY.name}/: {csv_file}")

    matched_rows = []
    total_matches = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or column not in reader.fieldnames:
            raise ValueError(
                f"Column {column!r} not found. Available columns: {reader.fieldnames or []}"
            )

        for row in reader:
            cell = row.get(column) or ""
            if value.casefold() in cell.casefold():
                total_matches += 1
                if len(matched_rows) < limit:
                    matched_rows.append(row)

    return {
        "csv_file": csv_file,
        "column": column,
        "value": value,
        "total_matches": total_matches,
        "rows": matched_rows,
    }
