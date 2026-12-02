import importlib
import sys
from types import ModuleType

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def audio_api(monkeypatch):
    inference_package = ModuleType("inference")
    inference_package.__path__ = []
    inference_module = ModuleType("inference.inference")
    inference_module.MODEL_NAME = "test-model"
    inference_module.initialize_models = lambda: None
    inference_module.predict_audio = lambda _: {
        "prediction": "normal",
        "model": "test-model",
        "duration_seconds": 1.0,
        "sample_rate": 2000,
        "class_scores": {"normal": 0.9, "abnormal": 0.1},
        "score_type": "softmax_score",
    }

    preprocessing_package = ModuleType("preprocessing")
    preprocessing_package.__path__ = []
    preprocessing_module = ModuleType("preprocessing.audio")
    preprocessing_module.preprocess_audio = lambda _: (
        [],
        {"sample_rate": 2000, "duration_seconds": 1.0},
    )

    monkeypatch.setitem(sys.modules, "inference", inference_package)
    monkeypatch.setitem(sys.modules, "inference.inference", inference_module)
    monkeypatch.setitem(sys.modules, "preprocessing", preprocessing_package)
    monkeypatch.setitem(
        sys.modules,
        "preprocessing.audio",
        preprocessing_module,
    )
    sys.modules.pop("audio_engine.main", None)
    monkeypatch.delitem(sys.modules, "audio_engine.main", raising=False)

    audio_main = importlib.import_module("audio_engine.main")
    with TestClient(audio_main.app) as client:
        yield client


def test_audio_endpoint_rejects_non_wav_files(audio_api):
    response = audio_api.post(
        "/analyze",
        files={"audio": ("recording.mp3", b"audio", "audio/mpeg")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only WAV files are accepted"


def test_audio_endpoint_rejects_empty_files(audio_api):
    response = audio_api.post(
        "/analyze",
        files={"audio": ("recording.wav", b"", "audio/wav")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Empty audio file"


def test_audio_endpoint_returns_prediction_for_wav(audio_api):
    response = audio_api.post(
        "/analyze",
        files={"audio": ("recording.wav", b"wav data", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == "normal"
    assert response.json()["class_scores"] == {
        "normal": 0.9,
        "abnormal": 0.1,
    }
