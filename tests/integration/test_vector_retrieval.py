import importlib
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def retrieval_api(monkeypatch):
    passages = [
        {
            "text": "Retrieved passage",
            "source": "guideline.pdf",
            "title": "Guideline",
            "page": 2,
            "url": "",
            "score": 0.8,
        }
    ]
    retrieval_module = ModuleType("retrieval")
    retrieval_module.retrieve_esc_context = MagicMock(return_value=passages)
    ingest_module = ModuleType("ingest")
    ingest_module.ingest_pdfs = MagicMock()
    monkeypatch.setitem(sys.modules, "retrieval", retrieval_module)
    monkeypatch.setitem(sys.modules, "ingest", ingest_module)
    sys.modules.pop("vector_retrieval.app", None)
    monkeypatch.delitem(sys.modules, "vector_retrieval.app", raising=False)

    app_module = importlib.import_module("vector_retrieval.app")
    with TestClient(app_module.app) as client:
        yield (
            client,
            retrieval_module.retrieve_esc_context,
            ingest_module.ingest_pdfs,
            passages,
        )


def test_retrieve_endpoint_returns_passages_and_forwards_parameters(retrieval_api):
    client, retrieve, ingest, passages = retrieval_api

    response = client.post(
        "/retrieve",
        json={"query": "heart sound", "top_k": 3, "min_score": 0.4},
    )
    second_response = client.post(
        "/retrieve",
        json={"query": "normal heart sound"},
    )

    assert response.status_code == 200
    assert second_response.status_code == 200
    assert response.json() == {
        "status": "success",
        "count": 1,
        "passages": passages,
    }
    retrieve.assert_any_call(
        query="heart sound",
        top_k=3,
        min_score=0.4,
    )
    assert retrieve.call_count == 2
    ingest.assert_called_once()


def test_retrieve_endpoint_rejects_out_of_range_top_k(retrieval_api):
    client, retrieve, ingest, _ = retrieval_api

    response = client.post(
        "/retrieve",
        json={"query": "heart sound", "top_k": 0},
    )

    assert response.status_code == 422
    retrieve.assert_not_called()
    ingest.assert_called_once()
