import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

from orchestrator.agents import reasoning_agent as reasoning_agent_module


def test_reasoning_agent_validates_llm_json_and_emits_result(monkeypatch):
    llm_output = {
        "status": "supported",
        "assessment": "Clinical correlation is recommended.",
        "audio_findings": "Audio model prediction: abnormal",
        "recommendations": ["Seek clinical evaluation."],
        "evidence": [
            {
                "text": "Relevant passage",
                "source": "guideline.pdf",
                "page": 3,
            }
        ],
    }
    response = MagicMock()
    response.json.return_value = {
        "message": {"content": json.dumps(llm_output)}
    }
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.__aexit__.return_value = False
    client.post.return_value = response
    events = []
    monkeypatch.setattr(
        reasoning_agent_module.httpx,
        "AsyncClient",
        lambda timeout: client,
    )
    monkeypatch.setattr(
        reasoning_agent_module,
        "get_stream_writer",
        lambda: events.append,
    )

    result = asyncio.run(
        reasoning_agent_module.reasoning_agent(
            {
                "audio_findings": {"prediction": "abnormal"},
                "retrieved_context": [
                    {
                        "text": "Relevant passage",
                        "source": "guideline.pdf",
                        "page": 3,
                    }
                ],
            }
        )
    )

    assert result["final_answer"]["status"] == "supported"
    assert result["final_answer"]["evidence"][0]["source"] == "guideline.pdf"
    assert any(event["type"] == "result" for event in events)
    client.post.assert_awaited_once()


def test_reasoning_agent_returns_insufficient_evidence_without_context():
    result = asyncio.run(
        reasoning_agent_module.reasoning_agent(
            {
                "audio_findings": {"prediction": "normal"},
                "retrieved_context": [],
            }
        )
    )

    assert result["final_answer"]["status"] == "insufficient_evidence"
    assert result["final_answer"]["evidence"] == []
