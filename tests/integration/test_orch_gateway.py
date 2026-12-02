# tests/test_integration.py

from unittest.mock import patch
from fastapi.testclient import TestClient

from api_gateway.main import app

client = TestClient(app)


def test_gateway_calls_orchestrator():

    with patch(
        "gateway.main.httpx.post"
    ) as mock_post:

        mock_post.return_value.status_code = 200

        

        response = client.post(
            "/analyze_pcg",
            files={
                "file": (
                    "sample.wav",
                    b"fake audio data",
                    "audio/wav"
                )
            }
        )

        assert response.status_code == 200

        mock_post.assert_called_once()