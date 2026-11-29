import os

import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI(title="PCG API Gateway")


ORCHESTRATOR_URL = os.getenv(
    "ORCHESTRATOR_URL",
    "http://orchestrator:8002",
)


# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Health check
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "api-gateway"
    }


# PCG analysis endpoint
@app.post("/analyze_pcg")
async def analyze_pcg(audio: UploadFile = File(...)):

    filename = audio.filename or ""
    if not filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Only WAV files are accepted"
        )

    audio_data = await audio.read()
    if not audio_data:
        raise HTTPException(
            status_code=400,
            detail="Audio file is empty",
        )

    files = {
        "audio": (
            filename,
            audio_data,
            audio.content_type or "audio/wav",
        )
    }

    async with httpx.AsyncClient(timeout=360) as client:
        try:
            orchestrator_response = await client.post(
                f"{ORCHESTRATOR_URL}/analyze",
                files=files,
            )
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=503,
                detail="Agent Orchestrator is unavailable",
            ) from exc

        if orchestrator_response.status_code >= 400:
            try:
                detail = orchestrator_response.json().get(
                    "detail",
                    "Agent orchestration failed",
                )
            except ValueError:
                detail = "Agent orchestration failed"
            raise HTTPException(
                status_code=orchestrator_response.status_code,
                detail=detail,
            )

        try:
            return orchestrator_response.json()
        except ValueError as exc:
            raise HTTPException(
                status_code=502,
                detail="Agent Orchestrator returned an invalid response",
            ) from exc


# Frontend
app.mount(
    "/static",
    StaticFiles(directory="frontend"),
    name="static"
)


@app.get("/")
async def home():
    return FileResponse("frontend/index.html")