import asyncio
import json

import pytest
from pydantic import ValidationError

from orchestrator.agents.reasoning_agent import reasoning_agent
from orchestrator.schemas.output import CardioOutput


def valid_output():
    return {
        "status": "supported",
        "assessment": "Clinical correlation is recommended.",
        "audio_findings": "Audio model prediction: abnormal",
        "recommendations": ["Seek clinical evaluation."],
        "evidence": [
            {
                "text": "Relevant passage",
                "source": "guideline.pdf",
                "page": 2,
            }
        ],
    }


def test_llm_output_schema_accepts_valid_json():
    result = CardioOutput.model_validate_json(json.dumps(valid_output()))

    assert result.status == "supported"
    assert result.evidence[0].page == 2


@pytest.mark.parametrize(
    "payload",
    [
        "{not json}",
        json.dumps({**valid_output(), "status": "diagnosed"}),
        json.dumps({"status": "supported"}),
    ],
)
def test_llm_output_schema_rejects_invalid_json_or_fields(payload):
    with pytest.raises((ValidationError, ValueError)):
        CardioOutput.model_validate_json(payload)


def test_reasoning_agent_does_not_call_llm_without_evidence():
    result = asyncio.run(
        reasoning_agent(
            {
                "audio_findings": {"prediction": "normal"},
                "retrieved_context": [],
            }
        )
    )

    assert result["final_answer"]["status"] == "insufficient_evidence"
    assert result["final_answer"]["evidence"] == []
