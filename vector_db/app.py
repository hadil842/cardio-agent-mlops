from fastapi import HTTPException
from pydantic import BaseModel, Field

from retrieval import retrieve_esc_context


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