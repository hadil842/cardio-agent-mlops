import os

import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse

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

    client = httpx.AsyncClient(timeout=360)

    try:
        request = client.build_request(
            "POST",
            f"{ORCHESTRATOR_URL}/analyze/stream",
            files=files,
        )
        orchestrator_response = await client.send(request, stream=True)
    except httpx.RequestError as exc:
        await client.aclose()
        raise HTTPException(
            status_code=503,
            detail="Agent Orchestrator is unavailable",
        ) from exc

    if orchestrator_response.status_code >= 400:
        try:
            await orchestrator_response.aread()
            detail = orchestrator_response.json().get(
                "detail",
                "Agent orchestration failed",
            )
        except ValueError:
            detail = "Agent orchestration failed"
        await orchestrator_response.aclose()
        await client.aclose()
        raise HTTPException(
            status_code=orchestrator_response.status_code,
            detail=detail,
        )

    async def relay():
        try:
            async for chunk in orchestrator_response.aiter_raw():
                yield chunk
        finally:
            await orchestrator_response.aclose()
            await client.aclose()

    return StreamingResponse(relay(), media_type="text/event-stream")

# Frontend
app.mount(
    "/static",
    StaticFiles(directory="frontend"),
    name="static"
)


@app.get("/")
async def home():
    return FileResponse("frontend/index.html")