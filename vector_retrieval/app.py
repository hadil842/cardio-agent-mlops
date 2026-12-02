from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retrieval import retrieve_esc_context
from ingest import ingest_pdfs

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RetrivalService")


@asynccontextmanager
async def lifespan(app: FastAPI):

    ingest_pdfs()
    logger.info("Retireval service ready")
    yield
    logger.info("Retireval service shutting down")


app = FastAPI(
    title="PCG Retrieval Service",
    version="1.1.0",
    lifespan=lifespan,
)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "vector-retrieval",
    }

class RetrievalRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.30, ge=0, le=1)


@app.post("/retrieve")
def retrieve(request: RetrievalRequest):
    try:
        passages = retrieve_esc_context(
            query=request.query,
            top_k=request.top_k,
            min_score=request.min_score,
        )

        return {
            "status": "success",
            "count": len(passages),
            "passages": passages,
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))