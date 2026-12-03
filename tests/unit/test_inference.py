from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


class FakeDeepSession:
    def __init__(self, logits):
        self.logits = np.asarray([logits], dtype=np.float32)
        self.calls = 0

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def get_outputs(self):
        return [SimpleNamespace(name="logits")]

    def run(self, output_names, inputs):
        self.calls += 1
        return [self.logits]


class FakeClassicalSession:
    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def get_outputs(self):
        return [
            SimpleNamespace(name="label"),
            SimpleNamespace(name="scores"),
        ]

    def get_modelmeta(self):
        return SimpleNamespace(
            custom_metadata_map={
                "class_labels": '["abnormal", "normal"]',
            }
        )

    def run(self, output_names, inputs):
        return [
            np.asarray(["normal"]),
            np.asarray([[0.8, -0.8]], dtype=np.float32),
        ]


with patch(
    "onnxruntime.InferenceSession",
    side_effect=lambda *args, **kwargs: FakeDeepSession([0.0, 1.0]),
):
    from audio_engine.inference import inference


def test_default_model_uses_benchmark_selection(tmp_path, monkeypatch):
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "selected_model.json").write_text(
        '{"selected_model": "transformer_cnn"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(inference, "PROJECT_DIR", tmp_path)

    assert inference._default_model() == "transformer_cnn"


def test_default_model_falls_back_when_selection_is_missing(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(inference, "PROJECT_DIR", tmp_path)

    assert inference._default_model() == "resnet18"


def test_classical_scores_use_onnx_metadata_labels():
    result = inference._predict_with_onnx(
        FakeClassicalSession(),
        np.zeros((1, 26), dtype=np.float32),
    )

    assert result == {
        "prediction": "normal",
        "class_scores": {"abnormal": 0.8, "normal": -0.8},
        "score_type": "model_score",
    }


def test_predict_audio_averages_selected_model_folds_and_applies_threshold(
    monkeypatch,
):
    fold_logits = [[0.0, 2.0]] * 4 + [[2.0, 0.0]]
    fold_sessions = [FakeDeepSession(logits) for logits in fold_logits]
    monkeypatch.setattr(inference, "MODEL_NAME", "transformer_cnn")
    monkeypatch.setattr(inference, "models", fold_sessions)
    monkeypatch.setattr(inference, "ABNORMAL_THRESHOLD", 0.75)
    monkeypatch.setattr(
        inference,
        "load_audio",
        lambda _: np.ones(inference.SAMPLE_RATE, dtype=np.float32),
    )
    monkeypatch.setattr(
        inference,
        "extract_spectrogram",
        lambda _: np.zeros((1, 1, 128, 128), dtype=np.float32),
    )

    result = inference.predict_audio("recording.wav")

    fold_probabilities = []
    for logits in fold_logits:
        shifted = np.asarray(logits) - np.max(logits)
        probabilities = np.exp(shifted) / np.sum(np.exp(shifted))
        fold_probabilities.append(probabilities)
    expected_probabilities = np.mean(fold_probabilities, axis=0)

    assert result["model"] == "transformer_cnn"
    assert result["prediction"] == "normal"
    assert result["score_type"] == "ensemble_softmax_score"
    assert result["duration_seconds"] == 1.0
    assert result["sample_rate"] == inference.SAMPLE_RATE
    assert result["class_scores"]["normal"] == pytest.approx(
        expected_probabilities[0],
        abs=0.0001,
    )
    assert result["class_scores"]["abnormal"] == pytest.approx(
        expected_probabilities[1],
        abs=0.0001,
    )
    assert all(session.calls == 1 for session in fold_sessions)


def test_load_selected_models_loads_all_five_deep_folds(
    tmp_path,
    monkeypatch,
):
    model_paths = [
        tmp_path / f"transformer_cnn_fold_{fold}.onnx"
        for fold in range(1, inference.N_FOLDS + 1)
    ]
    for path in model_paths:
        path.touch()

    loaded_paths = []
    monkeypatch.setattr(inference, "MODEL_NAME", "transformer_cnn")
    monkeypatch.setattr(inference, "DEEP_DIR", tmp_path)
    monkeypatch.setattr(
        inference.ort,
        "InferenceSession",
        lambda path, providers: loaded_paths.append(path) or object(),
    )

    sessions = inference.load_selected_models()

    assert len(sessions) == inference.N_FOLDS
    assert [str(path) for path in model_paths] == loaded_paths


def test_load_selected_models_rejects_incomplete_deep_folds(
    tmp_path,
    monkeypatch,
):
    for fold in range(1, inference.N_FOLDS):
        (tmp_path / f"transformer_cnn_fold_{fold}.onnx").touch()
    monkeypatch.setattr(inference, "MODEL_NAME", "transformer_cnn")
    monkeypatch.setattr(inference, "DEEP_DIR", tmp_path)

    with pytest.raises(
        FileNotFoundError,
        match=f"Expected {inference.N_FOLDS} fold models",
    ):
        inference.load_selected_models()
