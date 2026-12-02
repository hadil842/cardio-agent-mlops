import asyncio
from unittest.mock import AsyncMock, MagicMock

from orchestrator.agents import knowledge_agent as knowledge_agent_module


def test_knowledge_agent_returns_retrieved_passages(monkeypatch):
    passages = [
        {
            "text": "Reference passage",
            "source": "guideline.pdf",
            "page": 4,
            "score": 0.82,
        }
    ]
    response = MagicMock()
    response.json.return_value = {"count": 1, "passages": passages}
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.__aexit__.return_value = False
    client.post.return_value = response
    monkeypatch.setattr(
        knowledge_agent_module.httpx,
        "AsyncClient",
        lambda timeout: client,
    )

    result = asyncio.run(
        knowledge_agent_module.knowledge_agent(
            {
                "audio_findings": {
                    "prediction": "abnormal",
                    "class_scores": {"abnormal": 0.8},
                }
            }
        )
    )

    assert result["retrieved_context"] == passages
    assert result["retrieved_result"] == passages
    request = client.post.await_args
    assert request.args[0].endswith("/retrieve")
    assert request.kwargs["json"]["top_k"] == 5
    assert "abnormal" in request.kwargs["json"]["query"]


def test_knowledge_agent_reports_retrieval_failure(monkeypatch):
    response = MagicMock()
    response.raise_for_status.side_effect = (
        knowledge_agent_module.httpx.HTTPStatusError(
            "retrieval unavailable",
            request=MagicMock(),
            response=MagicMock(),
        )
    )
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.__aexit__.return_value = False
    client.post.return_value = response
    monkeypatch.setattr(
        knowledge_agent_module.httpx,
        "AsyncClient",
        lambda timeout: client,
    )

    result = asyncio.run(
        knowledge_agent_module.knowledge_agent(
            {"audio_findings": {"prediction": "normal"}}
        )
    )

    assert result["retrieved_context"] == []
    assert result["errors"]
