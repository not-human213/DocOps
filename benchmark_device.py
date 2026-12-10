"""Benchmark embedding and CrossEncoder reranking latency on CPU vs GPU (CUDA).

Run locally (CPU) or on a Colab/Kaggle T4 GPU to generate a CPU vs GPU timing table.
"""

import time

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

SAMPLE_CHUNKS = [
    (
        f"Chunk {i}: DocOps Copilot allows users to upload PDF documents and CSV spreadsheets, "
        "split PDFs into overlapping 1000-character chunks, embed them into a Qdrant vector store, "
        "rerank top candidates with a CrossEncoder, and stream grounded answers with page citations."
    )
    * 3
    for i in range(30)
]
SAMPLE_QUERY = "How does DocOps Copilot retrieve and rerank PDF chunks with citations?"


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def benchmark_device(device: str) -> dict[str, float]:
    embedder = SentenceTransformer(EMBEDDING_MODEL, device=device)
    reranker = CrossEncoder(RERANKER_MODEL, device=device)
    pairs = [(SAMPLE_QUERY, chunk) for chunk in SAMPLE_CHUNKS[:15]]

    # Warm up model kernels/caches so cold-start overhead doesn't skew timings.
    embedder.encode(["warmup"], show_progress_bar=False, normalize_embeddings=True)
    reranker.predict([(SAMPLE_QUERY, "warmup")], show_progress_bar=False)
    sync(device)

    t0 = time.perf_counter()
    embedder.encode(SAMPLE_CHUNKS, show_progress_bar=False, normalize_embeddings=True)
    sync(device)
    chunk_embed_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    embedder.encode(SAMPLE_QUERY, show_progress_bar=False, normalize_embeddings=True)
    sync(device)
    query_embed_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    reranker.predict(pairs, batch_size=8, show_progress_bar=False)
    sync(device)
    rerank_ms = (time.perf_counter() - t0) * 1000

    return {
        "chunk_embed_ms": chunk_embed_ms,
        "query_embed_ms": query_embed_ms,
        "rerank_ms": rerank_ms,
        "retrieval_total_ms": query_embed_ms + rerank_ms,
    }


def main() -> None:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
        print(f"GPU detected: {torch.cuda.get_device_name(0)}\n")
    else:
        print("No CUDA GPU detected on this machine; running CPU benchmark only.")
        print("Run this script on Colab/Kaggle with a T4 GPU enabled to capture GPU timings.\n")

    results = {dev: benchmark_device(dev) for dev in devices}

    print("| Operation | CPU (ms) | GPU (ms) |")
    print("|---|---:|---:|")
    rows = [
        ("Embed 30 PDF chunks", "chunk_embed_ms"),
        ("Embed 1 search query", "query_embed_ms"),
        ("CrossEncoder rerank (15 pairs)", "rerank_ms"),
        ("Total retrieval (query + rerank)", "retrieval_total_ms"),
    ]
    for label, key in rows:
        cpu_val = f"{results['cpu'][key]:.1f}"
        gpu_val = f"{results['cuda'][key]:.1f}" if "cuda" in results else "N/A (run on T4)"
        print(f"| {label} | {cpu_val} | {gpu_val} |")


if __name__ == "__main__":
    main()
