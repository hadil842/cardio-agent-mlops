from fastapi import FastAPI, UploadFile, File, HTTPException
import tempfile
import os

from preprocessing.audio import preprocess_audio


app = FastAPI(
    title="PCG Audio Engine",
    version="1.0.0"
)


@app.get("/health")
async def health():

    return {
        "status": "ok",
        "service": "audio-engine"
    }


@app.post("/analyze")
async def analyze(audio: UploadFile = File(...)):

    if not audio.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Only WAV files are accepted"
        )

    audio_data = await audio.read()

    if not audio_data:
        raise HTTPException(
            status_code=400,
            detail="Empty audio file"
        )

    # Temporary file
    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as temp_file:

        temp_file.write(audio_data)
        temp_path = temp_file.name

    try:

        # Preprocessing
        features, metadata = preprocess_audio(
            temp_path
        )

        return {
            "status": "success",
            "filename": audio.filename,
            "metadata": metadata,
            "features": features.tolist()
        }

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)