from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI(title="PCG API Gateway")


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

    if not audio.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Only WAV files are accepted"
        )

    return {
        "status": "success",
        "filename": audio.filename,
        "message": "File received successfully"
    }


# Frontend
app.mount(
    "/static",
    StaticFiles(directory="frontend"),
    name="static"
)


@app.get("/")
async def home():
    return FileResponse("frontend/index.html")