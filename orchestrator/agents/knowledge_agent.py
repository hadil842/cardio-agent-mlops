import logging
import os

import httpx


logger = logging.getLogger(__name__)


async def knowledge_agent(state):

    findings = state.get("audio_findings", {})
    prediction = findings.get("prediction")

    if not prediction:
        raise ValueError("Missing audio prediction.")

    class_scores = findings.get("class_scores", {})

    query = f"""
    Heart sound classification result: {prediction}.

    Model class scores: {class_scores}.

    Find relevant information about:
    - Interpretation of this heart sound.
    - Possible clinical significance.
    - Relevant ESC cardiology recommendations.
    - Appropriate clinical evaluation.
    """
    retrieval_url = os.getenv(
        "RETRIEVAL_URL",
        "http://vector-retrieval:8003",
    )

    params = {
        "query": query,
        "top_k": 5,
        "min_score": 0.30,
    }

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{retrieval_url}/retrieve",
                json=params,
            )
            response.raise_for_status()
            retrieval_result = response.json()
        context = retrieval_result.get("passages", [])
    except (
        httpx.RequestError,
        httpx.HTTPStatusError,
        ValueError,
    ) as exc:
        logger.error(
            "Knowledge retrieval failed: %s",
            exc,
        )
        context = []
        return {
            "retrieved_result": [],
            "retrieved_context": [],
            "errors": [
                "Knowledge retrieval service is unavailable "
                "or returned an invalid response."
            ],
        }

    logger.info(
        "Retrieved %d ESC passages",
        retrieval_result.get("count", len(context)),
    )

    return {
        "retrieved_result": context,
        "retrieved_context": context
    }