
import logging
import os
from collections.abc import Mapping

import httpx

from graph.state import CardioState


logger = logging.getLogger(__name__)


async def audio_agent(state: CardioState):
    logger.info("[AudioAgent] Processing audio file")

    audio = state.get("audio")
    if not audio:
        raise ValueError("Audio file is missing from workflow state")

    filename = audio.get("filename")
    content = audio.get("content")
    if not filename or not content:
        raise ValueError("Audio file name or content is missing")

    audio_url = os.getenv(
        "AUDIO_ENGINE_URL",
        "http://audio-engine:8001",
    ).rstrip("/")
    files = {
        "audio": (
            filename,
            content,
            audio.get("content_type") or "audio/wav",
        )
    }

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{audio_url}/analyze",
                files=files,
            )
            response.raise_for_status()
            audio_result = response.json()
    except (
        httpx.RequestError,
        httpx.HTTPStatusError,
        ValueError,
    ) as exc:
        logger.exception("Audio engine request failed")
        raise RuntimeError(
            "Audio engine is unavailable or returned an invalid response"
        ) from exc

    if not isinstance(audio_result, Mapping):
        raise ValueError("Audio Engine response must be an object")

    if audio_result.get("status") != "success":
        raise ValueError("Audio Engine analysis was unsuccessful")

    prediction = audio_result.get("prediction")

    if prediction is None:
        raise ValueError("Audio prediction is missing")

    class_scores = audio_result.get("class_scores") or {}
    if not isinstance(class_scores, Mapping):
        raise ValueError("Audio class scores must be an object")

    confidence = None
    score_type = audio_result.get("score_type")
    if class_scores and score_type in {
        "probability",
        "softmax_score",
        "ensemble_softmax_score",
        "cross_model_confidence",
    }:
        confidence = class_scores.get(prediction)

    findings = {
        "prediction": prediction,
        "confidence": confidence,
        "model_confidences": audio_result.get("model_confidences"),
        "class_scores": class_scores,
        "score_type": audio_result.get("score_type"),
        "model": audio_result.get("model"),
        "duration_seconds": audio_result.get("duration_seconds"),
        "sample_rate": audio_result.get("sample_rate"),
        "metadata": audio_result.get("metadata"),
    }

    logger.info(
        "[AudioAgent] Prediction: %s | Confidence: %s",
        prediction,
        confidence
    )

    return {
        "audio_findings": findings
    }
