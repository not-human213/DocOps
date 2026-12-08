from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "pdf_chunks"
QDRANT_PATH = Path(__file__).parent / "qdrant_data"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.embedding_model = await run_in_threadpool(
        SentenceTransformer, EMBEDDING_MODEL_NAME, device="cpu"
    )
    app.state.qdrant = QdrantClient(path=str(QDRANT_PATH))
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


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")

    try:
        reader = PdfReader(BytesIO(contents))
        text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read this PDF.") from exc

    if not text:
        raise HTTPException(status_code=422, detail="No extractable text was found in the PDF.")

    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunks = [text[start : start + CHUNK_SIZE] for start in range(0, len(text), step)]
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
