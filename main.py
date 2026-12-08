import logging
import os
import re
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from pypdf import PdfReader
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# Load local secrets before the embedding model or Gemini client is initialized.
load_dotenv(Path(__file__).with_name(".env"))

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "pdf_chunks"
QDRANT_PATH = Path(__file__).parent / "qdrant_data"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.embedding_model = await run_in_threadpool(
        SentenceTransformer, EMBEDDING_MODEL_NAME, device="cpu"
    )
    app.state.qdrant = QdrantClient(path=str(QDRANT_PATH))
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    app.state.gemini = genai.Client(api_key=gemini_api_key) if gemini_api_key else None
    if not app.state.qdrant.collection_exists(COLLECTION_NAME):
        app.state.qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=app.state.embedding_model.get_sentence_embedding_dimension(),
                distance=Distance.COSINE,
            ),
        )
    try:
        yield
    finally:
        app.state.qdrant.close()


app = FastAPI(title="PDF Upload API", lifespan=lifespan)

# Allows the local HTML frontend to call this API during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_id: str | None = None
    limit: int = Field(default=5, ge=1, le=10)


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")

    try:
        reader = PdfReader(BytesIO(contents))
        parts = []
        page_ranges = []
        position = 0
        for page_number, page in enumerate(reader.pages, start=1):
            if parts:
                parts.append("\n")
                position += 1
            page_text = page.extract_text() or ""
            page_start = position
            parts.append(page_text)
            position += len(page_text)
            if page_text.strip():
                page_ranges.append((page_number, page_start, position))
        text = "".join(parts)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read this PDF.") from exc

    if not text.strip():
        raise HTTPException(status_code=422, detail="No extractable text was found in the PDF.")

    step = CHUNK_SIZE - CHUNK_OVERLAP
    starts = list(range(0, len(text), step))
    chunks = [text[start : start + CHUNK_SIZE] for start in starts]
    chunk_pages = [
        [page for page, page_start, page_end in page_ranges if page_start < start + len(chunk) and page_end > start]
        for start, chunk in zip(starts, chunks)
    ]
    vectors = await run_in_threadpool(
        app.state.embedding_model.encode,
        chunks,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    document_id = str(uuid4())
    points = [
        PointStruct(
            id=str(uuid4()),
            vector=vector.tolist(),
            payload={
                "document_id": document_id,
                "filename": file.filename,
                "chunk_index": index,
                "page_numbers": chunk_pages[index],
                "text": chunk,
            },
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]
    await run_in_threadpool(
        app.state.qdrant.upsert,
        collection_name=COLLECTION_NAME,
        points=points,
    )

    return {
        "message": "PDF chunks embedded and stored successfully.",
        "filename": file.filename,
        "document_id": document_id,
        "size_bytes": len(contents),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "chunks_stored": len(points),
        "collection": COLLECTION_NAME,
    }


@app.post("/ask")
async def ask_question(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be blank.")
    if app.state.gemini is None:
        raise HTTPException(
            status_code=503,
            detail="Set the GEMINI_API_KEY environment variable to enable question answering.",
        )

    query_vector = await run_in_threadpool(
        app.state.embedding_model.encode,
        question,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    query_filter = None
    if request.document_id:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=request.document_id),
                )
            ]
        )
    results = await run_in_threadpool(
        app.state.qdrant.query_points,
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        query_filter=query_filter,
        limit=request.limit,
        with_payload=True,
    )
    hits = results.points
    if not hits:
        return {
            "answer": "I couldn't find relevant passages in the uploaded PDFs.",
            "cited_chunks": [],
        }

    passages = []
    for number, point in enumerate(hits, start=1):
        payload = point.payload or {}
        page_numbers = payload.get("page_numbers") or [1]
        passages.append(
            f"[{number}] File: {payload.get('filename', 'unknown')}; "
            f"pages: {page_numbers}\n{payload.get('text', '')}"
        )

    try:
        response = await run_in_threadpool(
            app.state.gemini.models.generate_content,
            model=GEMINI_MODEL,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Answer using only the retrieved passages. Cite supporting passages inline "
                    "with their bracketed numbers, for example [1]. If the passages do not contain "
                    "the answer, say so and do not invent facts."
                )
            ),
            contents=f"Question: {question}\n\nRetrieved passages:\n" + "\n\n".join(passages),
        )
    except Exception as exc:
        logging.exception("Gemini generate_content request failed")
        raise HTTPException(
            status_code=502,
            detail=f"Gemini request failed ({type(exc).__name__}). Check the FastAPI terminal for details.",
        ) from exc

    answer = response.text or "I couldn't generate an answer from the retrieved passages."
    cited_numbers = {int(number) for number in re.findall(r"\[(\d+)\]", answer)}
    cited_chunks = []
    for number, point in enumerate(hits, start=1):
        if number not in cited_numbers:
            continue
        payload = point.payload or {}
        stored_page_numbers = payload.get("page_numbers")
        cited_chunks.append(
            {
                "citation": f"[{number}]",
                "document_id": payload.get("document_id"),
                "filename": payload.get("filename"),
                "chunk_index": payload.get("chunk_index"),
                # Older Qdrant records have no page metadata; use page 1 as a
                # fallback. Re-upload older multi-page PDFs to get exact pages.
                "page_numbers": stored_page_numbers or [1],
                "page_number_source": "stored" if stored_page_numbers else "fallback",
                "text": payload.get("text", ""),
            }
        )

    return {"answer": answer, "cited_chunks": cited_chunks}
