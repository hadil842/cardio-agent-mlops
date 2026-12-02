import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.agents import audio_agent as audio_agent_module


def test_audio_agent_maps_audio_engine_response(monkeypatch):
    response = MagicMock()
    response.json.return_value = {
        "status": "success",
        "prediction": "abnormal",
        "class_scores": {"normal": 0.2, "abnormal": 0.8},
        "score_type": "cross_model_confidence",
        "model": "resnet18",
        "model_confidences": {"resnet18": 0.8, "svm": 0.7},
        "duration_seconds": 1.5,
        "sample_rate": 2000,
        "metadata": {"n_mfcc": 13},
    }
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.__aexit__.return_value = False
    client.post.return_value = response
    monkeypatch.setattr(
        audio_agent_module.httpx,
        "AsyncClient",
        lambda timeout: client,
    )

    result = asyncio.run(
        audio_agent_module.audio_agent(
            {
                "audio": {
                    "filename": "heart.wav",
                    "content": b"wav data",
                    "content_type": "audio/wav",
                }
            }
        )
    )

    assert result["audio_findings"]["prediction"] == "abnormal"
    assert result["audio_findings"]["confidence"] == 0.8
    assert result["audio_findings"]["model"] == "resnet18"
    assert result["audio_findings"]["model_confidences"] == {
        "resnet18": 0.8,
        "svm": 0.7,
    }
    client.post.assert_awaited_once()


def test_audio_agent_rejects_missing_audio():
    with pytest.raises(
        ValueError,
        match="Audio file is missing from workflow state",
    ):
        asyncio.run(audio_agent_module.audio_agent({}))
