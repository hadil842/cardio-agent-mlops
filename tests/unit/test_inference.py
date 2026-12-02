from types import SimpleNamespace

import numpy as np

from audio_engine.inference import inference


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


def test_classical_margin_confidence_follows_predicted_label():
    result = inference._predict_with_onnx(
        FakeClassicalSession(),
        np.zeros((1, 26), dtype=np.float32),
    )

    assert result["prediction"] == "normal"
    assert result["score_type"] == "margin_confidence"
    assert result["class_scores"]["normal"] > result["class_scores"]["abnormal"]


def test_predict_audio_runs_all_models_and_returns_most_confident(monkeypatch):
    deep_sessions = {
        "custom_cnn": FakeDeepSession([0.0, 4.0]),
        "resnet18": FakeDeepSession([2.0, 0.0]),
        "transformer_cnn": FakeDeepSession([0.0, 1.0]),
    }
    model_sessions = {
        "decision_tree": [FakeClassicalSession()],
        "svm": [FakeClassicalSession()],
        **{name: [session] for name, session in deep_sessions.items()},
    }
    classical_calls = []

    def fake_classical_prediction(session, inputs):
        classical_calls.append(session)
        return {
            "prediction": "normal",
            "class_scores": {"normal": 0.7, "abnormal": 0.3},
            "score_type": "probability",
        }

    monkeypatch.setattr(
        inference,
        "initialize_models",
        lambda: model_sessions,
    )
    monkeypatch.setattr(
        inference,
        "load_audio",
        lambda _: np.ones(inference.SAMPLE_RATE, dtype=np.float32),
    )
    monkeypatch.setattr(
        inference,
        "extract_mfcc",
        lambda _: np.zeros(26, dtype=np.float32),
    )
    monkeypatch.setattr(
        inference,
        "extract_spectrogram",
        lambda _: np.zeros((1, 1, 128, 128), dtype=np.float32),
    )
    monkeypatch.setattr(
        inference,
        "waveform_to_image",
        lambda _: np.zeros((1, 128, 128), dtype=np.float32),
    )
    monkeypatch.setattr(
        inference,
        "_predict_with_onnx",
        fake_classical_prediction,
    )

    result = inference.predict_audio("recording.wav")

    assert len(classical_calls) == 2
    assert all(session.calls == 1 for session in deep_sessions.values())
    assert result["model"] == "custom_cnn"
    assert result["prediction"] == "abnormal"
    assert result["confidence"] == result["model_confidences"]["custom_cnn"]
    assert set(result["model_confidences"]) == set(inference.AVAILABLE_MODELS)
