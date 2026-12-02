
import os

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


QDRANT_URL = os.getenv("QDRANT_URL", "http://vector_db:6333")
COLLECTION_NAME = "esc_recommendations"
MODEL_PATH = os.getenv("EMBED_MODEL_PATH", "/models/all-MiniLM-L6-v2")

_client = None
_encoder = None


def get_client() -> QdrantClient:
    global _client

    if _client is None:
        _client = QdrantClient(url=QDRANT_URL)

    return _client


def get_encoder() -> SentenceTransformer:
    global _encoder

    if _encoder is None:
        _encoder = SentenceTransformer(MODEL_PATH, local_files_only=True)

    return _encoder


def retrieve_esc_context(
    query: str,
    top_k: int = 5,
    min_score: float = 0.30,
) -> list[dict]:
    """
    Retrieve the most semantically relevant ESC passages.

    Returns passage text, source PDF, page number and similarity score.
    min_score is an initial configurable threshold, not a
    clinically validated relevance threshold.
    """
    if not query or not query.strip():
        return []

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")

    if not 0 <= min_score <= 1:
        raise ValueError("min_score must be between 0 and 1")

    client = get_client()

    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError(
            f"Qdrant collection '{COLLECTION_NAME}' does not exist. "
            "Run ingest_esc.py first."
        )

    encoder = get_encoder()

    query_vector = encoder.encode(
        query.strip(),
        normalize_embeddings=True,
    ).tolist()

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )

    passages = []

    for point in response.points:
        if point.score < min_score:
            continue

        payload = point.payload or {}

        passages.append({
            "text": payload.get("text", ""),
            "source": payload.get("source", ""),
            "title": payload.get("title", ""),
            "page": payload.get("page"),
            "url": payload.get("url", ""),
            "score": round(point.score, 4),
        })

    return passages


if __name__ == "__main__":
    question = input("Enter your question: ")

    results = retrieve_esc_context(question)

    if not results:
        print("No sufficiently relevant passages were found.")
    else:
        for index, result in enumerate(results, start=1):
            print(f"\n--- Result {index} ---")
            print(f"Source: {result['source']}")
            print(f"Page: {result['page']}")
            print(f"Similarity: {result['score']}")
            print(result["text"])
