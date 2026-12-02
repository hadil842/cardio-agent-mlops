
import hashlib
import os
from pathlib import Path

import pymupdf
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


# Paths
BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "data"

# Qdrant configuration
QDRANT_URL = os.getenv("QDRANT_URL", "http://vector_db:6333")
COLLECTION_NAME = "esc_recommendations"

MODEL_PATH = os.getenv("EMBED_MODEL_PATH", "/models/all-MiniLM-L6-v2")
VECTOR_SIZE = 384

# Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 16


def extract_pdf_pages(pdf_path: Path) -> list[dict]:
    """Extract text page by page, preserving PDF page numbers."""
    pages = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "text": text,
                    "page": page_number,
                    "title": pdf_path.stem,
                    "source": pdf_path.name,
                    "url": "",
                })

    return pages


def chunk_text(text: str) -> list[str]:
    """Split extracted text into overlapping character chunks."""
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        # Prefer ending at a word boundary.
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


def get_client() -> QdrantClient:
    client = QdrantClient(url=QDRANT_URL)
    client.get_collections()  # Check that Qdrant is reachable.
    return client


def create_collection_if_needed(client: QdrantClient) -> None:
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )
        print(f"Created collection: {COLLECTION_NAME}")


def ingest_pdfs() -> None:
    if not PDF_DIR.exists():
        raise FileNotFoundError(f"PDF directory not found: {PDF_DIR}")

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {PDF_DIR}")

    client = get_client()
    create_collection_if_needed(client)

    print(f"Loading embedding model: {MODEL_PATH}")
    encoder = SentenceTransformer(MODEL_PATH, local_files_only=True)

    total_chunks = 0

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")
        pages = extract_pdf_pages(pdf_path)

        if not pages:
            print(
                f"WARNING: No extractable text in {pdf_path.name}. "
                "It may be a scanned PDF requiring OCR."
            )
            continue

        records = []

        for page_data in pages:
            chunks = chunk_text(page_data["text"])

            for chunk_index, chunk in enumerate(chunks):
                # Stable IDs make re-ingestion of unchanged chunks
                # update the same Qdrant points instead of duplicating them.
                unique_key = (
                    f"{page_data['source']}|"
                    f"{page_data['page']}|"
                    f"{chunk_index}|{chunk}"
                )
                point_id = hashlib.sha256(
                    unique_key.encode("utf-8")
                ).hexdigest()[:32]

                payload = {
                    "text": chunk,
                    "source": page_data["source"],
                    "title": page_data["title"],
                    "page": page_data["page"],
                    "chunk_index": chunk_index,
                    "url": page_data["url"],
                }

                records.append((point_id, chunk, payload))

        for start in range(0, len(records), BATCH_SIZE):
            batch = records[start:start + BATCH_SIZE]
            texts = [record[1] for record in batch]

            vectors = encoder.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            points = [
                models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=payload,
                )
                for (point_id, _, payload), vector
                in zip(batch, vectors)
            ]

            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
                wait=True,
            )

        total_chunks += len(records)
        print(f"Indexed {len(records)} chunks from {pdf_path.name}")

    print(f"Ingestion finished. Processed {total_chunks} chunks.")
    print(
        "Qdrant point count:",
        client.get_collection(COLLECTION_NAME).points_count,
    )


if __name__ == "__main__":
    ingest_pdfs()
