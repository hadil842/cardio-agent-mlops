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
    CLASS_TO_CLINICAL = {
    "normal": "normal heart sounds S1 S2 without murmur",
    "abnormal": "cardiac murmur systolic diastolic auscultation"
    }

    def build_query(prediction: str, class_scores: dict, top_k: int = 2) -> str:
      concepts = [CLASS_TO_CLINICAL.get(prediction.lower())]
      state = " ".join(dict.fromkeys(concepts))

      return (
        f"{state}. "
        f"Interpretation and clinical significance of {prediction.lower()} heart sound, "
        f"ESC guideline recommendations and appropriate clinical evaluation."
    )

    query = build_query(prediction, class_scores)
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