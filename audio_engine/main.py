
from fastapi import FastAPI, UploadFile, File, HTTPException
from contextlib import asynccontextmanager
from pathlib import Path
import tempfile
import os
import logging

from inference.inference import (
    MODEL_NAME,
    initialize_models,
    predict_audio,
)

from preprocessing.audio import preprocess_audio


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("audio-engine")


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_models()
    logger.info("Audio engine ready with model: %s", MODEL_NAME)
    yield
    logger.info("Audio engine shutting down")


app = FastAPI(
    title="PCG Audio Engine",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "audio-engine",
        "model": MODEL_NAME,
    }


@app.post("/analyze")
async def analyze(audio: UploadFile = File(...)):
    filename = audio.filename or ""

    if Path(filename).suffix.lower() != ".wav":
        raise HTTPException(
            status_code=400,
            detail="Only WAV files are accepted",
        )

    audio_data = await audio.read()

    if not audio_data:
        raise HTTPException(
            status_code=400,
            detail="Empty audio file",
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False,
        ) as temp_file:
            temp_file.write(audio_data)
            temp_path = temp_file.name

        # Run model inference
        prediction = predict_audio(temp_path)

        # Preserve the existing preprocessing metadata if it works.
        # This is separate from the features used by the classifier.
        metadata = None
        try:
            _, metadata = preprocess_audio(temp_path)
        except Exception:
            logger.warning(
                "Existing metadata preprocessing failed",
                exc_info=True,
            )

        return {
            "status": "success",
            "service": "audio-engine",
            "filename": filename,
            "prediction": prediction["prediction"],
            "model": prediction["model"],
            "confidence": prediction.get("confidence"),
            "model_confidences": prediction.get("model_confidences"),
            "class_scores": prediction.get("class_scores"),
            "score_type": prediction.get("score_type"),
            "duration_seconds": prediction["duration_seconds"],
            "sample_rate": prediction["sample_rate"],
            "metadata": metadata,
        }

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as exc:
        logger.warning("Audio analysis rejected: %s", exc)
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Audio analysis failed")
        raise HTTPException(
            status_code=500,
            detail="Audio analysis failed. Check service logs.",
        ) from exc

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await audio.close()
