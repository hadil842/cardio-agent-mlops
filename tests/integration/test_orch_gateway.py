import importlib
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient


def test_gateway_relays_audio_to_orchestrator_stream(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2] / "api_gateway")
    gateway_module = importlib.import_module("api_gateway.main")

    requests = []
    clients = []
    stream_data = b'event: result\ndata: {"status":"supported"}\n\n'

    class FakeResponse:
        status_code = 200

        async def aiter_raw(self):
            yield stream_data

        async def aclose(self):
            return None

    class FakeClient:
        def __init__(self, timeout):
            self.closed = False
            clients.append(self)

        def build_request(self, method, url, files):
            request = SimpleNamespace(method=method, url=url, files=files)
            requests.append(request)
            return request

        async def send(self, request, stream):
            return FakeResponse()

        async def aclose(self):
            self.closed = True

    monkeypatch.setattr(
        gateway_module,
        "httpx",
        SimpleNamespace(AsyncClient=FakeClient, RequestError=Exception),
    )
    monkeypatch.setattr(
        gateway_module,
        "ORCHESTRATOR_URL",
        "http://orchestrator.test",
    )

    with TestClient(gateway_module.app) as client:
        response = client.post(
            "/analyze_pcg",
            files={"audio": ("sample.wav", b"wav data", "audio/wav")},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == stream_data
    assert requests[0].method == "POST"
    assert requests[0].url == "http://orchestrator.test/analyze/stream"
    assert "audio" in requests[0].files
    assert clients[0].closed
