import os
import httpx


VECTORDB_URL = os.getenv(
    "VECTORDB_URL",
    "http://vectordb:8003"
)


async def retrieve_esc_context(
    query: str,
    top_k: int = 5,
    min_score: float = 0.30,
) -> list[dict]:

    if not query or not query.strip():
        return []

    payload = {
        "query": query,
        "top_k": top_k,
        "min_score": min_score,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{VECTORDB_URL}/retrieve",
            json=payload,
        )

        response.raise_for_status()

        data = response.json()

    return data.get("passages", [])