
from pydantic import BaseModel, Field
from typing import List, Literal


class Evidence(BaseModel):
    text: str
    source: str
    page: int | None = None
    title: str = ""
    url: str = ""
    score: float | None = None


class CardioOutput(BaseModel):

    status: Literal[
        "supported",
        "insufficient_evidence"
    ]

    assessment: str

    audio_findings: str

    recommendations: List[str] = Field(
        default_factory=list
    )

    evidence: List[Evidence] = Field(
        default_factory=list
    )

    limitations: List[str] = Field(
        default_factory=list
    )
