import pytest
from pydantic import ValidationError

from orchestrator.schemas.output import CardioOutput


def test_cardio_output_accepts_supported_assessment_with_evidence():
    result = CardioOutput.model_validate(
        {
            "status": "supported",
            "assessment": "Findings require clinical correlation.",
            "audio_findings": "Audio model prediction: abnormal",
            "evidence": [
                {
                    "text": "Relevant passage",
                    "source": "guideline.pdf",
                    "page": 2,
                }
            ],
        }
    )

    assert result.status == "supported"
    assert result.evidence[0].source == "guideline.pdf"
    assert result.recommendations == []


@pytest.mark.parametrize(
    "payload",
    [
        {"assessment": "Missing required fields"},
        {
            "status": "unsupported",
            "assessment": "Unknown status",
            "audio_findings": "normal",
        },
    ],
)
def test_cardio_output_rejects_invalid_payloads(payload):
    with pytest.raises(ValidationError):
        CardioOutput.model_validate(payload)
