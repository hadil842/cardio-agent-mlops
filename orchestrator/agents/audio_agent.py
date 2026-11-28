
import logging

logger = logging.getLogger(__name__)


def audio_agent(state):

    logger.info("[AudioAgent] Processing audio results")

    audio_result = state.get("audio_result", {})

    if not audio_result:
        raise ValueError("Audio Engine result is missing")

    if audio_result.get("status") != "success":
        raise ValueError("Audio Engine analysis was unsuccessful")

    prediction = audio_result.get("prediction")

    if prediction is None:
        raise ValueError("Audio prediction is missing")

    class_scores = audio_result.get("class_scores") or {}

    # Extract confidence only if the score type is probability.
    confidence = None

    if (
        audio_result.get("score_type") == "probability"
        and class_scores
    ):
        confidence = class_scores.get(prediction)

    findings = {
        "prediction": prediction,
        "confidence": confidence,
        "class_scores": class_scores,
        "score_type": audio_result.get("score_type"),
        "model": audio_result.get("model"),
        "duration_seconds": audio_result.get("duration_seconds"),
        "sample_rate": audio_result.get("sample_rate"),
        "metadata": audio_result.get("metadata")
    }

    logger.info(
        "[AudioAgent] Prediction: %s | Confidence: %s",
        prediction,
        confidence
    )

    return {
        "audio_findings": findings
    }
